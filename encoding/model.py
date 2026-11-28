"""Coordinate queries attend to environmental tokens on their native grids."""

from contextlib import nullcontext
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .specs import DriverRegistry


ENCODER_FORMAT = 2


def weights_fingerprint(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def coordinate_features(metadata, static_mask=None):
    """Encode spherical position, calendar time, and spatial/temporal support."""
    lat, lon = torch.deg2rad(metadata[..., 0]), torch.deg2rad(metadata[..., 1])
    position = torch.stack((lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()), dim=-1)
    phase = 2 * torch.pi * metadata[..., 7] / metadata[..., 8].clamp_min(1)
    duration = (metadata[..., 5] - metadata[..., 4]).clamp_min(0)
    time = torch.stack((phase.sin(), phase.cos(), (metadata[..., 6] - 2000) / 100,
                        torch.log1p(duration) / 6), dim=-1)
    if static_mask is not None:
        time = time.masked_fill(static_mask.unsqueeze(-1), 0)
    support = torch.log1p(metadata[..., 2:4])
    return torch.cat((position, time, support), dim=-1)


class QueryEncoder(nn.Module):
    """Project query position, time interval, and spatial support into Q."""

    def __init__(self, hidden_dim=128, dropout=0.0):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(9, hidden_dim), nn.LayerNorm(hidden_dim),
                                         nn.Dropout(dropout))

    def forward(self, query):
        query = query.to(dtype=self.projection[0].weight.dtype)
        return self.projection(coordinate_features(query))


class EnvironmentalTokenEncoder(nn.Module):
    """Aggregate observed drivers within each native space-time token into K/V."""

    def __init__(self, registry, hidden_dim=128, dropout=0.0, spatial_offsets=False):
        super().__init__()
        drivers = list(registry.drivers.values())
        self.variable_embeddings = nn.Embedding(len(drivers), hidden_dim)
        self.value_directions = nn.Embedding(len(drivers), hidden_dim)
        self.source_embeddings = nn.Embedding(len(registry.sources), hidden_dim)
        self.category_embeddings = nn.ModuleDict({
            str(index): nn.Embedding(driver.categories, hidden_dim)
            for index, driver in enumerate(drivers) if driver.categories is not None
        })
        self.register_buffer("means", torch.tensor([driver.mean for driver in drivers], dtype=torch.float32))
        self.register_buffer("stds", torch.tensor([driver.std for driver in drivers], dtype=torch.float32))
        # Native grid spacing is already in the token's spatial support.
        self.projection = nn.Sequential(nn.Linear(2 * hidden_dim + 11 + 2 * spatial_offsets, hidden_dim),
                                         nn.LayerNorm(hidden_dim), nn.Dropout(dropout))

    def encode_tokens(self, batch, relative_time, spatial_offset=None):
        values = batch["values"].to(dtype=self.variable_embeddings.weight.dtype)
        valid = batch["variable_mask"] & torch.isfinite(values)
        values = values.masked_fill(~valid, 0)
        aggregated = values.new_zeros(*values.shape[:-1], self.variable_embeddings.embedding_dim)
        for index in range(values.shape[-1]):
            key = str(index)
            if key in self.category_embeddings:
                embedding = self.category_embeddings[key]
                categories = values[..., index]
                valid[..., index] &= ((categories >= 0) & (categories < embedding.num_embeddings)
                                      & (categories == categories.floor()))
                features = embedding(categories.clamp(0, embedding.num_embeddings - 1).long())
            else:
                normalized = (values[..., index] - self.means[index]) / self.stds[index]
                # A driver-specific slope preserves which variable supplied each value.
                features = normalized.unsqueeze(-1) * self.value_directions.weight[index]
            features = features + self.variable_embeddings.weight[index]
            aggregated = aggregated + features * valid[..., index:index + 1].to(features.dtype)
        aggregated = aggregated / valid.sum(dim=-1, keepdim=True).clamp_min(1)

        metadata = batch["metadata"].to(dtype=values.dtype)
        static = batch["static_mask"]
        source_ids = batch["source_ids"]
        features = [aggregated, self.source_embeddings(source_ids), coordinate_features(metadata, static),
                    relative_time.to(values.dtype).unsqueeze(-1), static.unsqueeze(-1).to(values.dtype)]
        if spatial_offset is not None:
            features.append(spatial_offset.to(values.dtype))
        return self.projection(torch.cat(features, dim=-1)), valid.any(dim=-1)

    def forward(self, batch):
        token_midpoint = (batch["metadata"][..., 4] + batch["metadata"][..., 5]) / 2
        query = batch["query"]
        query_midpoint = ((query[:, 4] + query[:, 5]) / 2).unsqueeze(-1)
        relative_time = ((token_midpoint - query_midpoint) / 365.25).masked_fill(batch["static_mask"], 0)
        tokens, mask = self.encode_tokens(batch, relative_time)
        return tokens, mask & batch["token_mask"]


class EnvironmentalEncoder(nn.Module):
    """Use one coordinate-conditioned attention path for point and area queries."""

    def __init__(self, registry, hidden_dim=128, latent_dim=128, attention_heads=4,
                 cross_attention_layers=1, dropout=0.0, *, spatial_offsets=False):
        super().__init__()
        if cross_attention_layers < 1:
            raise ValueError("cross_attention_layers must be at least 1")
        self.registry = DriverRegistry.from_dict(registry.to_dict())
        self.hidden_dim, self.latent_dim = hidden_dim, latent_dim
        self._config = dict(hidden_dim=hidden_dim, latent_dim=latent_dim, attention_heads=attention_heads,
                            cross_attention_layers=cross_attention_layers, dropout=dropout)
        self.query_encoder = QueryEncoder(hidden_dim, dropout)
        self.token_encoder = EnvironmentalTokenEncoder(registry, hidden_dim, dropout, spatial_offsets)
        self.attention = nn.ModuleList([
            nn.MultiheadAttention(hidden_dim, attention_heads, dropout=dropout, batch_first=True)
            for _ in range(cross_attention_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(cross_attention_layers)])
        self.final_projection = nn.Linear(hidden_dim, latent_dim)

    def forward(self, batch):
        tokens, mask = self.token_encoder(batch)
        if not mask.any(dim=-1).all():
            raise ValueError("Each query must have at least one valid environmental token")
        return self.attend(batch["query"], tokens, mask)

    def attend(self, metadata, tokens, mask):
        empty = ~mask.any(dim=-1)
        mask = mask.clone()
        mask[:, 0] |= empty
        query = self.query_encoder(metadata).unsqueeze(1)
        for attention, norm in zip(self.attention, self.norms):
            attended, _ = attention(query, tokens, tokens, key_padding_mask=~mask, need_weights=False)
            query = norm(query + attended.masked_fill(empty[:, None, None], 0))
        return self.final_projection(query.squeeze(1))

    def attend_indexed(self, metadata, tokens, indices, valid, block_days):
        """Apply the same cross-attention while projecting each native K/V row once."""
        query = self.query_encoder(metadata)
        for attention, norm in zip(self.attention, self.norms):
            dimension, heads = attention.embed_dim, attention.num_heads
            weights, bias = attention.in_proj_weight, attention.in_proj_bias
            key, value = F.linear(tokens, weights[dimension:], bias[dimension:]).chunk(2, dim=-1)
            projected = F.linear(query, weights[:dimension], bias[:dimension])
            output = []
            for first in range(0, len(projected), block_days):
                span = slice(first, first + block_days)
                rows = indices[span]
                mask = valid[rows]
                empty = ~mask.any(dim=-1)
                mask[:, 0] |= empty
                shape = (len(rows), -1, heads, dimension // heads)
                q = projected[span].reshape(shape).transpose(1, 2)
                k = key[rows].reshape(shape).transpose(1, 2)
                v = value[rows].reshape(shape).transpose(1, 2)
                attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :],
                                                          dropout_p=attention.dropout if self.training else 0.)
                attended = attention.out_proj(attended.reshape(len(rows), dimension))
                output.append(norm(query[span] + attended.masked_fill(empty[:, None], 0)))
            query = torch.cat(output)
        return self.final_projection(query)

    def to_config(self):
        return dict(self._config)


class SpatioTemporalEnvironmentalEncoder(nn.Module):
    """Encode native daily environments, reset GRU state per sequence, and read out the query days."""

    def __init__(self, registry, spatial_embedding_dim=64, gru_hidden_dim=64, embedding_dim=64,
                 attention_heads=4, gru_num_layers=1, bidirectional=False, cross_attention_layers=1,
                 dropout=0.0, spatial_batch_days=128):
        super().__init__()
        if spatial_batch_days < 1:
            raise ValueError("spatial_batch_days must be positive")
        self._config = dict(architecture="spatio_temporal_gru", spatial_embedding_dim=spatial_embedding_dim,
                            gru_hidden_dim=gru_hidden_dim, embedding_dim=embedding_dim, attention_heads=attention_heads,
                            gru_num_layers=gru_num_layers, bidirectional=bidirectional,
                            cross_attention_layers=cross_attention_layers, dropout=dropout,
                            spatial_batch_days=spatial_batch_days)
        self.spatial = EnvironmentalEncoder(registry, spatial_embedding_dim, spatial_embedding_dim,
                                            attention_heads, cross_attention_layers, dropout, spatial_offsets=True)
        self.registry = self.spatial.registry
        self.hidden_dim, self.latent_dim = spatial_embedding_dim, embedding_dim
        self.spatial_batch_days = spatial_batch_days
        self.missing_dynamic = nn.Parameter(torch.empty(spatial_embedding_dim))
        nn.init.normal_(self.missing_dynamic, std=0.02)
        self.gru = nn.GRU(spatial_embedding_dim, gru_hidden_dim, num_layers=gru_num_layers,
                          batch_first=True, bidirectional=bidirectional)
        state_dim = gru_hidden_dim * (1 + int(bidirectional))
        self.temporal_query = QueryEncoder(spatial_embedding_dim, dropout)
        self.temporal_key = nn.Linear(state_dim + 4, spatial_embedding_dim)
        self.temporal_value = nn.Linear(state_dim, spatial_embedding_dim)
        self.temporal_attention = nn.MultiheadAttention(spatial_embedding_dim, attention_heads,
                                                        dropout=dropout, batch_first=True)
        self.temporal_norm = nn.LayerNorm(spatial_embedding_dim)
        self.output = nn.Linear(spatial_embedding_dim, embedding_dim)

    def encode_daily(self, batch):
        """Return one spatial embedding per distinct daily query in this batch."""
        metadata = batch["metadata"]
        tokens, valid = self.spatial.token_encoder.encode_tokens(batch, metadata.new_zeros(len(metadata)),
                                                                batch["spatial_offset"])
        tokens = torch.cat((tokens, tokens.new_zeros(1, self.hidden_dim)))
        valid = torch.cat((valid, valid.new_zeros(1)))
        dynamic = torch.cat((batch["dynamic_tokens"], valid.new_zeros(1)))
        indices = batch["day_tokens"]
        result = self.spatial.attend_indexed(batch["day_query"], tokens, indices, valid, self.spatial_batch_days)
        missing = ~(valid & dynamic)[indices].any(dim=1, keepdim=True)
        return result + missing.to(result.dtype) * self.missing_dynamic.to(result.dtype)

    def encode_history(self, batch, daily):
        sequence = batch["sequence_days"]
        inputs = daily[sequence].masked_fill((sequence < 0).unsqueeze(-1), 0)
        lengths = batch["lengths"]
        # Keep recurrent states in parameter precision under mixed-precision attention.
        response = torch.backends.cudnn.flags(enabled=False) if batch["values"].requires_grad else nullcontext()
        with response, torch.autocast(device_type=inputs.device.type, enabled=False):
            inputs = inputs.to(self.gru.weight_ih_l0.dtype)
            if min(lengths) == inputs.shape[1]:
                states, _ = self.gru(inputs)
            else:
                packed = pack_padded_sequence(inputs, lengths, batch_first=True, enforce_sorted=False)
                packed_states, _ = self.gru(packed)
                states, _ = pad_packed_sequence(packed_states, batch_first=True, total_length=inputs.shape[1])
        return states

    def readout(self, batch, states):
        sequence, query = batch["sequence_days"], batch["query"]
        days = batch["day_query"][sequence]
        relative = days[..., 4] - query[:, None, 4]
        duration = query[:, 5] - query[:, 4]
        mask = (sequence >= 0) & (relative >= 0) & (relative < duration[:, None])
        phase = 2 * torch.pi * days[..., 7] / days[..., 8]
        time = torch.stack((relative / (duration[:, None] - 1).clamp_min(1), phase.sin(), phase.cos(),
                            (days[..., 6] - 2000) / 100), dim=-1)
        keys = self.temporal_key(torch.cat((states, time.to(states.dtype)), dim=-1))
        values = self.temporal_value(states)
        q = self.temporal_query(query).unsqueeze(1)
        attended, _ = self.temporal_attention(q, keys, values, key_padding_mask=~mask, need_weights=False)
        # Conditioning the pooled states also affects daily queries, whose
        # single valid attention weight is always one.
        gated = attended.squeeze(1) * (1 + q.squeeze(1).tanh())
        return self.output(self.temporal_norm(gated))

    def forward(self, batch):
        return self.readout(batch, self.encode_history(batch, self.encode_daily(batch)))

    def to_config(self):
        return dict(self._config)


def build_encoder(registry, config):
    options = dict(config)
    architecture = options.pop("architecture", "cross_attention")
    if architecture == "spatio_temporal_gru":
        return SpatioTemporalEnvironmentalEncoder(registry, **options)
    if architecture == "cross_attention":
        return EnvironmentalEncoder(registry, **options)
    raise ValueError(f"Unknown environmental encoder architecture: {architecture}")


def save_encoder(path, encoder, sampling=None):
    """Export the online encoder with its driver schema and model configuration."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format_version": ENCODER_FORMAT, "registry": encoder.registry.to_dict(),
                "model_config": encoder.to_config(), "sampling": sampling, "state_dict": encoder.state_dict()}, path)


def load_encoder(path, map_location="cpu"):
    """Load an exported encoder and disable dropout for inference."""
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    if checkpoint.get("format_version", 1) not in (1, ENCODER_FORMAT):
        raise ValueError("Unsupported environmental encoder export version")
    registry = DriverRegistry.from_dict(checkpoint["registry"])
    encoder = build_encoder(registry, checkpoint["model_config"])
    encoder.load_state_dict(checkpoint["state_dict"])
    return encoder.to(map_location).eval()

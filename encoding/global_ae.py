"""Point and causal annual-sequence autoencoders for the Task 1 environment."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from baseline.physics import PHYSICS_TARGETS
from .environment import ANNUAL, DYNAMIC, FEATURES, STATIC_CATEGORICAL, STATIC_CONTINUOUS
from .global_ae_data import QUERY_DAYS


MODEL_NAMES = ("point_vanilla", "point_physics", "temporal_vanilla", "temporal_physics")
CONTINUOUS = ("static_continuous", "dynamic", "annual")
VARIABLES = (*STATIC_CONTINUOUS, *STATIC_CATEGORICAL, *DYNAMIC, *ANNUAL, *PHYSICS_TARGETS)
RECON_SIZE = sum(map(len, FEATURES.values()))
GROUPS = (slice(0, 7), slice(7, 10), slice(10, 15), slice(15, 17))
INPUT_VERSION = "global-5km-environment-encoder-v1"
INPUT_KEYS = ("time_valid", "query_starts", "physics", "physics_valid",
              *(key for name in FEATURES for key in (name, f"{name}_valid")))


def load_frozen_encoder(path, device="cpu"):
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if artifact.get("format") != INPUT_VERSION:
        raise ValueError("Unsupported frozen global environment encoder")
    encoder = GlobalEncoder(artifact["temporal"], artifact["architecture"], artifact["statistics"])
    encoder.load_state_dict(artifact["weights"])
    return encoder.to(device).eval().requires_grad_(False)


class EnvironmentInput(nn.Module):
    def __init__(self, statistics, category_dim, physics_statistics=None):
        super().__init__()
        self.groups = (*CONTINUOUS, "physics") if physics_statistics is not None else CONTINUOUS
        for name in self.groups:
            stats = physics_statistics if name == "physics" else statistics[name]
            for field in ("mean", "std"):
                self.register_buffer(f"{name}_{field}", torch.tensor(stats[field], dtype=torch.float32))
        self.categories = nn.ModuleList()
        for index, vocab in enumerate(statistics["categories"]):
            self.register_buffer(f"vocab_{index}", torch.tensor(vocab, dtype=torch.int16))
            self.categories.append(nn.Embedding(len(vocab) + 1, category_dim))
        self.width = RECON_SIZE * 2 - len(STATIC_CATEGORICAL) + len(STATIC_CATEGORICAL) * category_dim

    def normalize(self, raw):
        normalized = {}
        for name in self.groups:
            if name not in raw:
                continue
            valid = raw[f"{name}_valid"]
            if name != "static_continuous" and "time_valid" in raw:
                valid = valid & raw["time_valid"][..., None]
            mean, std = getattr(self, f"{name}_mean"), getattr(self, f"{name}_std")
            normalized[name] = torch.where(valid, (raw[name].float() - mean) / std, 0)
            normalized[f"{name}_valid"] = valid
        indices, masks = [], []
        for i, (raw_ids, valid) in enumerate(zip(raw["static_categorical"].unbind(-1),
                                                  raw["static_categorical_valid"].unbind(-1))):
            vocab = getattr(self, f"vocab_{i}")
            if len(vocab):
                bucket = torch.searchsorted(vocab, raw_ids.contiguous()).clamp_max(len(vocab) - 1)
                valid = valid & (vocab[bucket] == raw_ids)
                ids = torch.where(valid, bucket + 1, 0)
            else:
                valid = torch.zeros_like(valid)
                ids = torch.zeros_like(raw_ids, dtype=torch.long)
            indices.append(ids)
            masks.append(valid)
        normalized["static_categorical"] = torch.stack(indices, dim=-1)
        normalized["static_categorical_valid"] = torch.stack(masks, dim=-1)
        normalized.update({key: raw[key] for key in ("time_valid", "query_starts") if key in raw})
        return normalized

    def forward(self, batch):
        categories = [table(ids) for table, ids in zip(self.categories, batch["static_categorical"].unbind(-1))]
        static = torch.cat((batch["static_continuous"], *categories, batch["static_continuous_valid"],
                            batch["static_categorical_valid"]), dim=-1)
        if batch["dynamic"].ndim == 3:
            static = static[:, None, :].expand(-1, batch["dynamic"].size(1), -1)
        return torch.cat((static, batch["dynamic"], batch["annual"], batch["dynamic_valid"], batch["annual_valid"]), dim=-1)


def gather_days(values, offsets):
    return values.gather(1, offsets[..., None].expand(-1, -1, values.size(-1)))


def masked_mean(hidden, mask):
    return torch.where(mask[..., None], hidden, 0).sum(1, dtype=torch.float32) / mask.sum(1, keepdim=True).clamp_min(1)


class GlobalEncoder(nn.Module):
    def __init__(self, temporal, config, statistics, physics_statistics=None):
        super().__init__()
        self.temporal = temporal
        self.inputs = EnvironmentInput(statistics, config["categorical_embedding_dim"], physics_statistics)
        width, latent = self.inputs.width, config["embedding_dim"]
        if temporal:
            self.gru = nn.GRU(width, config["gru_hidden_dim"], num_layers=config["gru_layers"], batch_first=True)
            self.projection = nn.Linear(config["gru_hidden_dim"], latent)
        else:
            self.point = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, latent))

    def hidden(self, batch):
        return self.gru(self.inputs(batch))[0]

    def queries(self, batch):
        hidden = self.hidden(batch)
        starts = batch["query_starts"].long()
        pooled = []
        for i, days in enumerate(QUERY_DAYS):
            offsets = starts[:, i:i + 1] + torch.arange(days, device=hidden.device)
            pooled.append(gather_days(hidden, offsets).mean(1, dtype=torch.float32))
        pooled.append(masked_mean(hidden, batch["time_valid"]))
        return self.projection(torch.stack(pooled, dim=1))

    def _inference_batch(self, raw, *, temporal):
        device = self.inputs.static_continuous_mean.device
        batch = {key: torch.as_tensor(value, device=device) for key, value in raw.items() if key in INPUT_KEYS}
        if batch["dynamic"].ndim == (2 if temporal else 1):
            batch = {key: value.unsqueeze(0) for key, value in batch.items()}
        return self.inputs.normalize(batch)

    @torch.inference_mode()
    def encode_point(self, raw):
        """Encode Task 1 get_points/get_point data to [N, embedding_dim]."""
        if self.temporal:
            raise ValueError("encode_point requires a Point encoder")
        return self.point(self.inputs(self._inference_batch(raw, temporal=False)))

    @torch.inference_mode()
    def encode_sequence(self, raw):
        """Encode the full valid prefix of each Task 1 sequence."""
        if not self.temporal:
            raise ValueError("encode_sequence requires a Temporal encoder")
        batch = self._inference_batch(raw, temporal=True)
        return self.projection(masked_mean(self.hidden(batch), batch["time_valid"]))

    @torch.inference_mode()
    def encode_temporal_query(self, raw, start, end):
        """Encode the half-open day offsets [start, end) within each input sequence."""
        if not self.temporal:
            raise ValueError("encode_temporal_query requires a Temporal encoder")
        batch = self._inference_batch(raw, temporal=True)
        valid = batch["time_valid"]
        lengths = valid.sum(dim=1)
        start = torch.as_tensor(start, dtype=torch.long, device=valid.device).broadcast_to(lengths.shape)
        end = torch.as_tensor(end, dtype=torch.long, device=valid.device).broadcast_to(lengths.shape)
        if ((start < 0) | (end <= start) | (end > lengths)).any():
            raise ValueError("Temporal query is outside a sequence's valid calendar days")
        prefix = int(end.max())
        for name in ("dynamic", "dynamic_valid", "annual", "annual_valid", "time_valid"):
            batch[name] = batch[name][:, :prefix]
        days = torch.arange(prefix, device=valid.device)
        mask = (days >= start[:, None]) & (days < end[:, None]) & valid[:, :prefix]
        return self.projection(masked_mean(self.hidden(batch), mask))


class StaticHeads(nn.Module):
    def __init__(self, statistics):
        super().__init__()
        self.continuous = nn.Linear(128, len(STATIC_CONTINUOUS))
        self.categorical = nn.ModuleList(nn.Linear(128, max(len(vocab), 1)) for vocab in statistics["categories"])

    def forward(self, hidden):
        return {"static_continuous": self.continuous(hidden),
                "static_categorical": [head(hidden) for head in self.categorical]}


class GlobalAutoencoder(nn.Module):
    def __init__(self, name, config, prepared):
        super().__init__()
        if name not in MODEL_NAMES:
            raise ValueError(f"Unknown global autoencoder: {name}")
        self.temporal, self.physics = name.startswith("temporal"), name.endswith("physics")
        statistics = prepared["statistics"]
        latent = config["embedding_dim"]
        self.encoder = GlobalEncoder(self.temporal, config, statistics, prepared["physics"] if self.physics else None)
        self.static_decoder = nn.Sequential(nn.Linear(latent, 128), nn.GELU())
        self.static_heads = StaticHeads(statistics)
        if self.temporal:
            self.temporal_decoder = nn.Sequential(nn.Linear(latent + 3, 128), nn.GELU(), nn.Linear(128, len(DYNAMIC) + len(ANNUAL)))
        else:
            self.temporal_decoder = nn.Linear(128, len(DYNAMIC) + len(ANNUAL))
        # Initialize the additional head after all shared parameters.
        if self.physics:
            self.physics_head = (nn.Sequential(nn.Linear(latent + 3, 128), nn.GELU(), nn.Linear(128, len(PHYSICS_TARGETS)))
                                 if self.temporal else nn.Linear(latent, len(PHYSICS_TARGETS)))

    def _physics(self, features):
        with torch.autocast(device_type=features.device.type, enabled=False):
            return self.physics_head(features.float())

    def forward(self, batch):
        if self.temporal:
            z = self.encoder.queries(batch)
            return z, self.decode_queries(z, batch)
        z = self.encoder.point(self.encoder.inputs(batch))
        hidden = self.static_decoder(z)
        predicted = self.static_heads(hidden)
        predicted["dynamic"], predicted["annual"] = self.temporal_decoder(hidden).split((len(DYNAMIC), len(ANNUAL)), dim=-1)
        if self.physics:
            predicted["physics"] = self._physics(z)
        return z, predicted

    def decode_queries(self, z, batch):
        static = self.static_heads(self.static_decoder(z))
        lengths = batch["time_valid"].sum(1, keepdim=True)
        outputs = []
        for i, width in enumerate((*QUERY_DAYS, batch["time_valid"].size(1))):
            offsets = torch.arange(width, device=z.device)
            days = batch["query_starts"][:, i:i + 1].long() + offsets
            annual = i == len(QUERY_DAYS)
            phase = days * (2 * math.pi) / lengths.clamp_min(1)
            position = offsets.expand_as(days) / ((lengths - 1).clamp_min(1) if annual else max(width - 1, 1))
            time = torch.stack((phase.sin(), phase.cos(), position), dim=-1).to(z.dtype)
            features = torch.cat((z[:, i:i + 1].expand(-1, width, -1), time), dim=-1)
            daily, yearly = self.temporal_decoder(features).split((len(DYNAMIC), len(ANNUAL)), dim=-1)
            predicted = {"static_continuous": static["static_continuous"][:, i],
                         "static_categorical": [head[:, i] for head in static["static_categorical"]],
                         "dynamic": daily, "annual": yearly}
            if self.physics:
                predicted["physics"] = self._physics(features)
            target = {key: (gather_days(value, days) if not annual and key.startswith(("dynamic", "annual", "physics"))
                            else value) for key, value in batch.items() if key not in ("query_starts", "time_valid")}
            outputs.append((predicted, target))
        return outputs


def error_totals(prediction, target):
    sums, counts = [], []
    for name in ("static_continuous", "static_categorical", "dynamic", "annual", "physics"):
        if name not in prediction:
            continue
        valid = target[f"{name}_valid"]
        if name == "static_categorical":
            errors = []
            for logits, ids, mask in zip(prediction[name], target[name].unbind(-1), valid.unbind(-1)):
                ce = F.cross_entropy(logits.float(), (ids - 1).clamp_min(0), reduction="none")
                errors.append(torch.where(mask, ce, 0).sum())
            sums.append(torch.stack(errors))
        else:
            delta = torch.where(valid, prediction[name].float() - target[name], 0)
            sums.append(delta.square().reshape(-1, delta.size(-1)).sum(dim=0))
        counts.append(valid.reshape(-1, valid.size(-1)).sum(dim=0))
    return torch.cat(sums), torch.cat(counts)


def point_counts(batch):
    groups = ("static_continuous", "static_categorical", "dynamic", "annual", "physics")
    days = batch["time_valid"].sum(dim=1, keepdim=True)
    counts = []
    for name in groups:
        if name in batch:
            valid = batch[f"{name}_valid"]
            counts.append((valid * days).sum(0) if name.startswith("static") else valid.sum((0, 1)))
    return torch.cat(counts)


def loss_weights(counts):
    """Return hierarchical variable weights with empty groups removed from their parent mean."""
    active = counts > 0
    variables = [active[..., group] for group in GROUPS]
    groups = torch.stack([present.any(dim=-1) for present in variables], dim=-1)
    children = groups.unflatten(-1, (2, 2)).sum(dim=-1)
    root = (children > 0).sum(dim=-1, keepdim=True).clamp_min(1)
    group_denominator = children.repeat_interleave(2, dim=-1).clamp_min(1) * root
    reconstruction = torch.cat([present / (present.sum(dim=-1, keepdim=True).clamp_min(1) * group_denominator[..., i:i + 1])
                                for i, present in enumerate(variables)], dim=-1)
    physics_active = active[..., RECON_SIZE:]
    physics = physics_active / physics_active.sum(dim=-1, keepdim=True).clamp_min(1)
    combined = torch.cat((reconstruction / (1 + physics_active.any(dim=-1, keepdim=True)),
                          physics / (1 + groups.any(dim=-1, keepdim=True))), dim=-1)
    return reconstruction, physics, combined


def query_loss(sums, counts):
    weights = loss_weights(counts)[-1]
    losses = (sums / counts.clamp_min(1) * weights).sum(dim=-1)
    return losses.sum() / counts.any(dim=-1).sum().clamp_min(1)

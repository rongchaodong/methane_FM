"""Predict future environmental representations with an EMA target encoder."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .model import QueryEncoder, save_encoder


class LatentPredictor(nn.Module):
    """Condition a past representation on future coordinates and support."""

    def __init__(self, hidden_dim=128, latent_dim=128):
        super().__init__()
        self.query_encoder = QueryEncoder(hidden_dim=hidden_dim)
        self.projection = nn.Sequential(
            nn.Linear(latent_dim + hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, context_embedding, future_query):
        query_embedding = self.query_encoder(future_query)
        return self.projection(torch.cat((context_embedding, query_embedding), dim=-1))


class EnvironmentalJEPA(nn.Module):
    """Online encoder, frozen EMA target, and a future latent predictor."""

    def __init__(self, encoder, ema_momentum=0.996, variance_weight=0.0,
                 variance_target=1.0, target_weights=None):
        super().__init__()
        self.online_encoder = encoder
        self.target_encoder = deepcopy(encoder).requires_grad_(False)
        self.target_encoder.eval()
        self.predictor = LatentPredictor(encoder.hidden_dim, encoder.latent_dim)
        self.ema_momentum = ema_momentum
        self.variance_weight = variance_weight
        self.variance_target = variance_target
        weights = None if target_weights is None else torch.tensor(target_weights, dtype=torch.float32)
        if weights is not None and (weights.ndim != 1 or not weights.isfinite().all()
                                    or (weights < 0).any() or weights.sum() <= 0):
            raise ValueError("target_weights must be finite, nonnegative, and have a positive sum")
        self.register_buffer("target_weights", weights, persistent=False)

    def train(self, mode=True):
        super().train(mode)
        self.target_encoder.eval()
        return self

    @torch.no_grad()
    def update_target(self):
        """Update after a successful optimizer step."""
        for online, target in zip(self.online_encoder.parameters(), self.target_encoder.parameters()):
            target.lerp_(online, 1 - self.ema_momentum)
        for online, target in zip(self.online_encoder.buffers(), self.target_encoder.buffers()):
            target.copy_(online)

    def forward(self, batch):
        context_embedding = self.online_encoder(batch["context"])
        future = batch["targets"]
        if isinstance(future, dict):
            # The EMA shares daily projections across the nested horizons. Each
            # target still runs its own zero-initialized recurrent sequence.
            horizons = len(future["lengths"]) // len(context_embedding)
            predictions = self.predictor(context_embedding.repeat(horizons, 1), future["query"])
            with torch.no_grad():
                targets = self.target_encoder(future)
            predictions = predictions.reshape(horizons, *context_embedding.shape).transpose(0, 1)
            targets = targets.reshape(horizons, *context_embedding.shape).transpose(0, 1)
        else:
            predictions = torch.stack([self.predictor(context_embedding, item["query"]) for item in future], dim=1)
            with torch.no_grad():
                targets = torch.stack([self.target_encoder(item) for item in future], dim=1)
        target_losses = (predictions.float() - targets.float()).square().mean(dim=(0, 2))
        if self.target_weights is None:
            jepa_loss = target_losses.mean()
        else:
            if target_losses.shape != self.target_weights.shape:
                raise ValueError("target_weights must match the number of future targets")
            jepa_loss = (target_losses * self.target_weights).sum() / self.target_weights.sum()
        variance_loss = jepa_loss.new_zeros(())
        if self.variance_weight:
            # This batch variance penalty discourages, but does not prevent, collapse.
            standard_deviation = (context_embedding.float().var(dim=0, unbiased=False) + 1e-4).sqrt()
            variance_loss = F.relu(self.variance_target - standard_deviation).mean()
        return {
            "loss": jepa_loss + self.variance_weight * variance_loss,
            "jepa_loss": jepa_loss,
            "variance_loss": variance_loss,
            "target_losses": target_losses,
            "predictions": predictions,
            "targets": targets,
            "context_embedding": context_embedding,
        }

    def save_encoder(self, path, sampling=None):
        save_encoder(path, self.online_encoder, sampling)

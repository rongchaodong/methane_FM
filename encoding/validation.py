"""Sample-weighted and stratified JEPA evaluation."""

from datetime import timedelta

import numpy as np
import torch

from .sampling import query_region, query_season
from .specs import EPOCH


class ValidationMetrics:
    def __init__(self, model, target_names, *, grouped=True):
        self.names = target_names
        self.weights = model.target_weights.detach().cpu().numpy() if model.target_weights is not None else None
        self.weight, self.variance_target = model.variance_weight, model.variance_target
        self.grouped = grouped
        self.groups = {}

    def update(self, query, output):
        errors = (output["predictions"].float() - output["targets"].float()).square().mean(-1).cpu().numpy()
        latent = output["context_embedding"].float().cpu().numpy().astype(np.float64)
        squares = latent ** 2
        self._add(("all", ""), errors, latent, squares)
        if not self.grouped:
            return
        indices = {}
        for i, row in enumerate(query.tolist()):
            lat, lon, width, width_lon, start, end = row[:6]
            date = EPOCH + timedelta(days=start)
            duration = f"{end - start:g}day"
            support = f"{width:.4g}deg" if width == width_lon else f"{width:.4g}x{width_lon:.4g}deg"
            pairs = (("context", duration), ("support", support), ("support_context", f"{support}/{duration}"),
                     ("year", str(date.year)), ("season", query_season(date.month)),
                     ("region", query_region(lat, lon)))
            for key in pairs:
                indices.setdefault(key, []).append(i)
        for key, rows in indices.items():
            self._add(key, errors[rows], latent[rows], squares[rows])

    def _add(self, key, errors, latent, squares):
        count, totals, sums, sums_squared = self.groups.setdefault(
            key, (0, np.zeros(errors.shape[1]), np.zeros(latent.shape[1]), np.zeros(latent.shape[1])))
        totals += errors.sum(0, dtype=np.float64)
        sums += latent.sum(0)
        sums_squared += squares.sum(0)
        self.groups[key] = count + len(errors), totals, sums, sums_squared

    def _metrics(self, state):
        count, totals, sums, squares = state
        target_mse = totals / count
        mse = float(np.average(target_mse, weights=self.weights))
        variance = np.maximum(squares / count - (sums / count) ** 2, 0)
        penalty = float(np.maximum(self.variance_target - np.sqrt(variance + 1e-4), 0).mean()) if self.weight else 0.0
        return {"samples": count, "loss": mse + self.weight * penalty, "jepa_loss": mse, "variance_loss": penalty,
                "latent_variance": float(variance.mean()), **dict(zip(self.names, target_mse.tolist()))}

    def report(self):
        if ("all", "") not in self.groups:
            raise RuntimeError("No valid JEPA validation queries")
        result = self._metrics(self.groups["all", ""])
        grouped = {}
        for (axis, label), state in self.groups.items():
            if axis != "all":
                grouped.setdefault(axis, {})[label] = self._metrics(state)
        regimes = list(grouped.get("support_context", {}).values())
        if regimes:
            metrics = {key: float(np.mean([item[key] for item in regimes]))
                       for key in ("loss", "jepa_loss", "variance_loss", "latent_variance", *self.names)}
            result["equal_weight_support_context"] = {"groups": len(regimes), **metrics}
        if grouped:
            result["strata"] = grouped
        return result

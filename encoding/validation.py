"""Sample-weighted and stratified JEPA evaluation."""

from datetime import datetime, timedelta

import numpy as np
import torch

from .sampling import query_region, query_season
from .dataset import EnvironmentalCollator
from .specs import EPOCH, QuerySpec


def pooled_variance_penalty(variance, target, weight):
    return float(np.maximum(target - np.sqrt(variance + 1e-4), 0).mean()) if weight else 0.0


class LatentMetrics:
    """Merge population moments and per-vector norms without storing the vectors."""

    def __init__(self, names, state=None):
        self.names = names
        self.state = {} if state is None else state

    def update(self, output):
        self.update_embeddings(output["context_embedding"])
        for label, key in (("ema_target", "targets"), ("predictor", "predictions")):
            values = output[key].detach().to(device="cpu", dtype=torch.float64)
            self._add(label, values.flatten(0, 1))
            for name, horizon in zip(self.names, values.unbind(1)):
                self._add(f"{label}_{name.removeprefix('target_').removesuffix('_loss')}", horizon)

    def update_embeddings(self, embeddings):
        self._add("context", embeddings.detach().to(device="cpu", dtype=torch.float64))

    def _add(self, name, vectors):
        dim = vectors.shape[-1]
        row = self.state.get(name)
        if row is None:
            row = self.state[name] = {"count": 0, "sum": vectors.new_zeros(dim),
                                      "gram": vectors.new_zeros((dim, dim)), "l2": 0.0}
        row["count"] += len(vectors)
        row["sum"].add_(vectors.sum(0))
        row["gram"].addmm_(vectors.T, vectors)
        row["l2"] += vectors.norm(dim=-1).sum().item()

    def report(self):
        result = {}
        for name, row in self.state.items():
            count = row["count"]
            mean = row["sum"].numpy() / count
            gram = row["gram"].numpy() / count
            covariance = gram - np.outer(mean, mean)
            spectrum = np.linalg.eigvalsh(covariance)[::-1].clip(min=0)
            total = spectrum.sum()
            share = spectrum / total if total else spectrum
            nonzero = share[share > 0]
            effective_rank = float(np.exp(-np.sum(nonzero * np.log(nonzero)))) if total else 0.0
            result[name] = {"vectors": count, "rms": float(np.sqrt(gram.diagonal().mean())),
                            "mean_l2_norm": row["l2"] / count,
                            "variance_by_dimension": covariance.diagonal().clip(min=0).tolist(),
                            "latent_variance": float(total / len(spectrum)), "covariance_spectrum": spectrum.tolist(),
                            "effective_rank": effective_rank, "top_variance_fractions": share[:5].tolist()}
        return result


class ValidationMetrics:
    def __init__(self, model, target_names, *, grouped=True):
        self.names = target_names
        self.weights = model.target_weights.detach().cpu().numpy() if model.target_weights is not None else None
        self.weight, self.variance_target = model.variance_weight, model.variance_target
        self.grouped = grouped
        self.groups = {}
        self.latents = LatentMetrics(target_names)
        self.batch_penalty_sum = 0.0

    def update(self, query, output):
        errors = (output["predictions"].float() - output["targets"].float()).square().mean(-1).cpu().numpy()
        latent = output["context_embedding"].float().cpu().numpy().astype(np.float64)
        squares = latent ** 2
        self.latents.update(output)
        variance_loss = output.get("variance_loss")
        penalty = (float(variance_loss) if variance_loss is not None
                   else pooled_variance_penalty(latent.var(0), self.variance_target, self.weight))
        self.batch_penalty_sum += len(latent) * penalty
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
        penalty = pooled_variance_penalty(variance, self.variance_target, self.weight)
        return {"samples": count, "loss": mse + self.weight * penalty, "jepa_loss": mse, "variance_loss": penalty,
                "prediction_mse": mse, "global_variance_penalty": penalty,
                "latent_variance": float(variance.mean()), **dict(zip(self.names, target_mse.tolist()))}

    def report(self):
        if ("all", "") not in self.groups:
            raise RuntimeError("No valid JEPA validation queries")
        result = self._metrics(self.groups["all", ""])
        result.update(batch_variance_penalty=self.batch_penalty_sum / result["samples"],
                      variance_loss_scope="pooled_validation", latents=self.latents.report())
        result["effective_rank"] = result["latents"]["context"]["effective_rank"]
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


@torch.inference_mode()
def weather_perturbations(encoder, gatherer, device, *, year, site=(40.25, -93.75)):
    """Measure latent response to real weather swaps and reversed history."""
    from .training import to_device

    collator = EnvironmentalCollator(gatherer.registry)
    day = datetime(year, 7, 1)
    base, reference = [to_device(collator.collate_contexts([gatherer.gather_sequence(
        QuerySpec(*site, date, date + timedelta(days=1)))]), device) for date in (day, day.replace(year=year - 1))]
    base_mask, other_mask = base["dynamic_tokens"], reference["dynamic_tokens"]
    original = encoder(base)
    current = base["metadata"][:, 4] == base["query"][0, 4]
    other_current = reference["metadata"][:, 4] == reference["query"][0, 4]
    previous = base_mask & ~current
    changed = {}
    controls = ["reordered_history"]
    if torch.equal(base["daily_dynamic_mask"], reference["daily_dynamic_mask"]):
        controls += ["different_current_weather", "different_history"]
    for name in controls:
        values = base["values"].clone()
        if name == "different_current_weather":
            values[base_mask & current] = reference["values"][other_mask & other_current]
        elif name == "different_history":
            values[previous] = reference["values"][other_mask & ~other_current]
        else:
            values[previous] = values[previous].flip(0)
        changed[name] = (encoder({**base, "values": values}) - original).float().square().mean().sqrt().item()
    return changed

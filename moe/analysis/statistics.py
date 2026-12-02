"""Streaming Signature descriptions and fixed-Validation expert removal."""

from collections import defaultdict
from math import sqrt

import numpy as np
import torch

from ..model import SignatureManager, TARGET_TYPES, supervision
from .inference import expert_color, expert_ids, infer_experts
from .inputs import arrays, batch_features, write_csv, write_json
from .response import DRIVERS, driver_positions, feature_columns


WEIGHT_EDGES = np.linspace(0., 1., 21)
DISTANCE_EDGES = np.r_[0., np.logspace(-3, 4, 15), np.inf]
FEATURE_EDGES = np.r_[-np.inf, [-4, -3, -2, -1, -.5, 0, .5, 1, 2, 3, 4], np.inf]
FRACTION_EDGES = np.linspace(0., 1., 13)


def signature_analysis(output, model, provider, loader, device, precision, metadata, *, observed_tasks=False):
    from .plots import matrix_plot, plt, save_figure

    checkpoint = model.signatures
    ids = expert_ids(model)
    dimension = model.latent_dim
    descriptor = SignatureManager(len(ids), dimension, 0, checkpoint.epsilon,
                                  checkpoint.distance_mode, checkpoint.groups).to(device)
    columns = feature_columns(provider.provenance, dimension)
    edges = [FRACTION_EDGES if row["group"] == "categorical_static_drivers" else FEATURE_EDGES
             for row in columns]
    coverage = np.zeros((len(TARGET_TYPES), len(ids)), dtype=np.int64)
    dominant_count = np.zeros_like(coverage)
    weight_hist = np.zeros((*coverage.shape, len(WEIGHT_EDGES) - 1), dtype=np.int64)
    distance_hist = np.zeros((*coverage.shape, len(DISTANCE_EDGES) - 1), dtype=np.int64)
    env_hist = np.zeros((*coverage.shape, dimension, len(FEATURE_EDGES) - 1), dtype=np.float64)
    n = 0
    for batch in loader:
        if batch is None:
            continue
        features = batch_features(provider, batch, device)
        result = infer_experts(model, features, precision=precision, include_signature=False, signature_distances=True)
        _, tasks, _, valid = supervision(batch, device)
        task_mask = valid[:, None].expand(-1, len(TARGET_TYPES))
        if observed_tasks:
            task_mask = task_mask & (tasks[:, None] == torch.arange(len(TARGET_TYPES), device=device))
        descriptor.update(features, result["routing_weights"], task_mask)
        values = arrays(result, "routing_weights", "signature_distance", "dominant_index")
        weights, distances, dominant = values["routing_weights"], values["signature_distance"], values["dominant_index"]
        n += int(valid.sum())
        x = features.cpu().numpy()
        for q, use in enumerate(task_mask.cpu().numpy().T):
            xq, wq = x[use], weights[use, q]
            if not len(xq):
                continue
            coverage[q] += (wq > 0).sum(axis=0)
            dominant_count[q] += np.bincount(dominant[use, q], minlength=len(ids))
            for k, responsibility in enumerate(wq.T):
                weight_hist[q, k] += np.histogram(responsibility, WEIGHT_EDGES)[0]
                distance = distances[use, q, k]
                distance_hist[q, k] += np.histogram(distance[np.isfinite(distance)], DISTANCE_EDGES)[0]
                responsibility = responsibility.astype(np.float64)
                for i, bins in enumerate(edges):
                    env_hist[q, k, i] += np.histogram(xq[:, i], bins, weights=responsibility)[0]
    if not n:
        raise ValueError("No usable samples for Signature analysis")

    summaries, features_csv, matrix, histograms = [], [], [], []
    for kind, signature in (("checkpoint_online", checkpoint), ("analysis_subset", descriptor)):
        distance = signature.diagnostics()["signature_distance"].cpu().numpy()
        mass, means, variance = (value.cpu().numpy() for value in (signature.weight, signature.mean, signature.variance))
        for q, task in enumerate(TARGET_TYPES):
            for k, expert in enumerate(ids):
                present = mass[q, k] > 0
                summaries.append({"signature": kind, "task": task, "expert_id": expert,
                                  "responsibility_mass": mass[q, k],
                                  "positive_weight_samples": coverage[q, k] if kind == "analysis_subset" else None,
                                  "dominant_samples": dominant_count[q, k] if kind == "analysis_subset" else None})
                for i, other in enumerate(ids):
                    matrix.append({"signature": kind, "task": task, "expert_id": expert, "other_expert_id": other,
                                   "distance": distance[q, k, i] if present and mass[q, i] > 0 else None})
                category_support = defaultdict(float)
                for i, spec in enumerate(columns):
                    if spec["unit"] == "fraction":
                        category_support[spec["driver"]] += means[q, k, i]
                for i, spec in enumerate(columns):
                    support = category_support.get(spec["driver"])
                    mean, var = means[q, k, i], variance[q, k, i]
                    features_csv.append({
                        "signature": kind, "task": task, "expert_id": expert, **spec,
                        "mean": mean if present else None, "variance": var if present else None,
                        "std": sqrt(var) if present else None,
                        "mean_display": mean * spec["scale"] + spec["offset"] if present else None,
                        "variance_display": var * spec["scale"] ** 2 if present else None,
                        "std_display": sqrt(var) * spec["scale"] if present else None,
                        "category_group_availability": support if present else None,
                        "category_fraction_given_available": mean / support if present and support else None,
                    })
            if (mass[q] > 0).any():
                labels = [row["column"] for row in columns]
                matrix_plot(output / f"signature_{kind}_{task}", np.where(mass[q, :, None] > 0, means[q], np.nan),
                            ids, f"{task.title()} Signature means ({kind})", column_labels=labels,
                            unit="Feature scale used by model", diverging=True)
                matrix_plot(output / f"signature_distance_{kind}_{task}",
                            np.where((mass[q, :, None] > 0) & (mass[q, None, :] > 0), distance[q], np.nan),
                            ids, f"{task.title()} Signature distances ({kind})", column_labels=ids,
                            unit="Standardized squared distance")
    for q, task in enumerate(TARGET_TYPES):
        for k, expert in enumerate(ids):
            for name, bins, counts in (("routing_weight", WEIGHT_EDGES, weight_hist[q, k]),
                                       ("distance_to_checkpoint_signature", DISTANCE_EDGES, distance_hist[q, k])):
                histograms.extend({"task": task, "expert_id": expert, "metric": name,
                                   "left": left, "right": right, "count": value}
                                  for left, right, value in zip(bins, bins[1:], counts))
    for name, rows in (("signature_summary", summaries), ("signature_features", features_csv),
                       ("signature_distance", matrix), ("routing_distributions", histograms)):
        write_csv(output / f"{name}.csv", rows, rows[0].keys())

    def environment_rows():
        for q, task in enumerate(TARGET_TYPES):
            for k, expert in enumerate(ids):
                for i, spec in enumerate(columns):
                    bins, counts = edges[i], env_hist[q, k, i]
                    display = bins * spec["scale"] + spec["offset"]
                    for left, right, value in zip(display, display[1:], counts):
                        yield dict(task=task, expert_id=expert, column=spec["column"], unit=spec["unit"],
                                   left=left, right=right, responsibility_mass=value)

    write_csv(output / "environment_distributions.csv", environment_rows(),
              ("task", "expert_id", "column", "unit", "left", "right", "responsibility_mass"))
    positions = driver_positions(columns)
    if positions:
        for q, task in enumerate(TARGET_TYPES):
            if not coverage[q].any():
                continue
            figure, axes = plt.subplots((len(positions) + 2) // 3, 3, figsize=(12, 8), layout="constrained")
            for axis, (driver, indices) in zip(axes.flat, positions.items()):
                i = next((i for i in indices if columns[i]["column"].endswith(".current.mean")), indices[0])
                spec = columns[i]
                boundaries = edges[i][1:-1] * spec["scale"] + spec["offset"]
                centers = np.r_[boundaries[0], (boundaries[:-1] + boundaries[1:]) / 2, boundaries[-1]]
                for k, expert in enumerate(ids):
                    counts = env_hist[q, k, i]
                    if counts.sum():
                        axis.plot(centers, counts / counts.sum(), "o-", ms=2, color=expert_color(expert), label=expert)
                axis.set(title=DRIVERS[driver], xlabel=spec["unit"], ylabel="Responsibility fraction per bin")
            for axis in axes.flat[len(positions):]:
                axis.axis("off")
            axes.flat[0].legend(fontsize=7)
            figure.suptitle(f"{task.title()} environmental feature distributions")
            save_figure(figure, output / f"environment_{task}")
    write_json(output / "signature.json", {
        **metadata, "samples": n, "tasks": list(TARGET_TYPES),
        "task_scope": "observed task per row" if observed_tasks else "both routers on the same feature samples",
        "distance_mode": checkpoint.distance_mode, "epsilon": checkpoint.epsilon,
        "signature_interpretation": "Responsibility-weighted environment distribution",
        "histogram_interpretation": "Unweighted routing/distance counts and responsibility-weighted feature bins. "
        "Category fractions are also reported conditional on available category support. "
        "Legacy raw values may represent missing continuous inputs with zero on the model scale.",
        "checkpoint_online": "Saved training statistics with possible inherited responsibility mass from splits",
        "analysis_subset": "New FP64 responsibility-weighted moments on the selected frozen data",
    })


def removal_predictions(result):
    """Return physical predictions for direct subtraction and remaining-router redistribution."""
    weights = result["routing_weights"].double()
    residual = result["residual_physical"].double()
    base = result["base_physical"].double()
    direct = result["prediction_physical"].double()[..., None] - result["contribution_physical"].double()
    redistributed, no_mass = [], []
    for k in range(weights.shape[-1]):
        remaining = weights.clone()
        remaining[..., k] = 0.
        mass = remaining.sum(dim=-1, keepdim=True)
        normalized = remaining / torch.where(mass > 0, mass, 1.)
        redistributed.append(base + (normalized * residual).sum(dim=-1))
        no_mass.append(mass[..., 0] == 0)
    return direct, torch.stack(redistributed, dim=-1), torch.stack(no_mass, dim=-1)


class RegressionMetrics:
    """FP64 pooled errors and centered label moments on shared sample support."""

    def __init__(self, columns):
        self.count = 0
        self.mean = 0.
        self.m2 = 0.
        self.sse = np.zeros(columns, dtype=np.float64)
        self.sae = np.zeros_like(self.sse)

    def update(self, target, predictions):
        mean = target.mean(dtype=np.float64)
        count = len(target)
        total = self.count + count
        delta = mean - self.mean
        self.m2 += np.square(target - mean).sum() + delta ** 2 * self.count * count / total
        self.mean += delta * count / total
        self.count = total
        errors = predictions - target[:, None]
        self.sse += np.square(errors).sum(axis=0)
        self.sae += np.abs(errors).sum(axis=0)

    def values(self):
        mse = self.sse / self.count
        r2 = 1. - self.sse / self.m2 if self.m2 > 0 else np.full_like(mse, np.nan)
        return {"rmse": np.sqrt(mse), "mae": self.sae / self.count, "r2": r2, "mse": mse}


def ablation_analysis(output, model, provider, loader, device, precision, metadata):
    ids = expert_ids(model)
    metrics = defaultdict(lambda: RegressionMetrics(1 + 2 * len(ids)))
    fallback_counts = defaultdict(lambda: np.zeros(len(ids), dtype=int))
    for batch in loader:
        if batch is None:
            continue
        x = batch_features(provider, batch, device)
        result = infer_experts(model, x, precision=precision, include_signature=False)
        direct, redistributed, fallback = removal_predictions(result)
        predictions = torch.cat((result["prediction_physical"][..., None], direct, redistributed), dim=-1).cpu().numpy()
        labels, tasks, _, valid = (value.numpy() for value in supervision(batch))
        products = np.asarray(batch["product"])
        fallback = fallback.cpu().numpy()
        for q, task in enumerate(TARGET_TYPES):
            for product in np.unique(products):
                mask = (products == product) & (tasks == q) & valid
                if mask.any():
                    metrics[product, task].update(labels[mask].astype(np.float64), predictions[mask, q])
                    fallback_counts[product, task] += fallback[mask, q].sum(axis=0)
    if not metrics:
        raise ValueError("No usable Validation predictions for expert ablation")
    rows = []
    for (product, task), metric in sorted(metrics.items()):
        values = metric.values()
        for mode, offset in (("full", 0), ("contribution_removal", 1), ("router_renormalization", 1 + len(ids))):
            for k, expert in enumerate(ids if offset else (None,)):
                position = k + offset
                row = {"product": product, "task": task, "expert_id": expert, "mode": mode, "samples": metric.count,
                       "base_only_fallback_samples": fallback_counts[product, task][k]
                       if mode == "router_renormalization" else 0}
                for name, scores in values.items():
                    row[name] = scores[position] if np.isfinite(scores[position]) else None
                    row[f"{name}_change"] = scores[position] - scores[0] if np.isfinite(scores[position]) else None
                rows.append(row)
    write_csv(output / "expert_ablation.csv", rows, rows[0].keys())
    write_json(output / "expert_ablation.json", {
        **metadata, "role": "validation", "metric_weighting": "sample equal, grouped by product and observed task",
        "metric_change": "removal minus full", "samples": int(sum(metric.count for metric in metrics.values())),
        "renormalization_zero_mass": "Shared base for K=1 or when all remaining stored weights are zero",
        "prediction": "Physical MoE output before any optional source calibration used for fitting",
    })

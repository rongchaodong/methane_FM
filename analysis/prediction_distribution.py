"""Plot the archived, single-product Raw MLPs without changing the baseline runs."""

from contextlib import closing
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache" / "matplotlib")
os.environ["XDG_CACHE_HOME"] = str(ROOT / ".cache")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import KernelDensity
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from baseline.features import MethaneMLP, environment_config
from baseline.manifests import digest, load_manifest, partitions
from baseline.raw_ablation import RAW_DIM, open_raw_cache
from baseline.train import CONFIG_PATH, ROLES, RegressionCollator
from encoding.environment import ANNUAL, DYNAMIC, STATIC_CATEGORICAL, STATIC_CONTINUOUS
from encoding.global_ae_downstream import _archived_raw
from encoding.training import load_config
from moe.encoder import EMBEDDING_VERSION_KEYS


TASKS = {"chamber": "Chamber  ·  Monthly uptake", "fluxnet": "FLUXNET  ·  Daily emission"}
UNITS = "mg CH₄ m⁻² day⁻¹"
K = 5
MIN_KDE = 20
BLUE, ORANGE, INK = "#17649B", "#CE521C", "#172F42"


def environmental_clusters(raw, columns, registry, train):
    # The last completed year is the same throughout each day or calendar month.
    continuous = ([f"{name}.current.mean" for name in DYNAMIC]
                  + [f"{name}.spatial_mean" for name in STATIC_CONTINUOUS]
                  + [f"{name}.last_visible" for name in ANNUAL])
    categorical = [f"{name}.fraction_category_{i}" for name in STATIC_CATEGORICAL
                   for i in range(registry.drivers[name].categories)]
    values = raw[:, [columns.index(name) for name in continuous]].astype(np.float64)
    categories = raw[:, [columns.index(name) for name in categorical]]
    # Fixed registry offsets and scales cancel under training-only standardization.
    scaler = StandardScaler().fit(values[train])
    drivers = np.column_stack((scaler.transform(values), categories))
    model = KMeans(n_clusters=K, random_state=42, n_init=10).fit(drivers[train])
    return model.predict(drivers) + 1


@torch.inference_mode()
def infer(config, manifest, product, registry, sampling, cache, identity, weights):
    options = identity["options"]
    model = MethaneMLP(RAW_DIM)
    model.load_state_dict(weights)
    model.eval()
    collate = RegressionCollator(registry, sampling, options, cache=cache)
    raw, truth, predictions, splits = [], [], [], []
    parts = partitions(config["manifest_dir"], manifest, product)
    for role, (segments, _) in zip(ROLES, parts):
        # Keep manifest order and all labels, including repeated Chamber queries.
        batch = collate(segments[0])
        inputs = batch["inputs"]
        if len(inputs) != identity["counts"][role]:
            raise ValueError(f"Unexpected membership for {product}/{role}")
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=options["mixed_precision"] == "bf16"):
            outputs = [model(x).float() for x in inputs.split(options["testing_batch_size"])]
        raw.append(inputs.numpy())
        truth.append(batch["target"].numpy())
        predictions.append(torch.cat(outputs).double().numpy())
        splits.append(np.full(len(inputs), role))

    stats = identity["target_normalization"]
    predicted = np.concatenate(predictions) * stats["std"] + stats["mean"]
    split = np.concatenate(splits)
    cluster = environmental_clusters(np.concatenate(raw), identity["source"]["definition"]["columns"],
                                     registry, split == "train")
    return dict(ground_truth=np.concatenate(truth), prediction=predicted, split=split, cluster=cluster)


def load_predictions(config, product, path):
    manifest = load_manifest(config["manifest_dir"], product)
    record, weights, _, directory = _archived_raw(config, manifest, product, 42)
    identity = record["identity"]
    registry, sampling, _ = environment_config(config["environment_config"])
    with closing(open_raw_cache(config, manifest, product, registry, sampling)) as cache:
        metadata = json.loads((cache.path / "metadata.json").read_text())
        source = identity["source"]
        if (identity["data"] != metadata["feature_identity"] or source["registry"] != registry.to_dict()
                or any(source[key] != metadata[key] for key in EMBEDDING_VERSION_KEYS)
                or identity["flux_unit"] != "mg_ch4_m2_day"):
            raise ValueError(f"Archived inputs or units do not match {directory}")
        key = digest([identity, record["selected_best"], cache.identity, K])
        if path.exists():
            with np.load(path) as saved:
                if saved["key"].item() == key:
                    print(f"Reusing {path}", flush=True)
                    return {name: saved[name] for name in ("ground_truth", "prediction", "split", "cluster")}
        print(f"Evaluating {directory / 'best.pt'}", flush=True)
        data = infer(config, manifest, product, registry, sampling, cache, identity, weights)
        np.savez_compressed(path, key=key, **data)
        return data


def panels(split):
    return (("All Samples", np.ones(len(split), dtype=bool)), ("Test Only", split == "testing"))


def save_figure(fig, axes, title, path):
    for ax in axes.flat:
        ax.grid(color="#E1E8EC", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, labelleft=True, labelbottom=True)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.68 / fig.get_figheight()), h_pad=1.6, w_pad=2)
    fig.suptitle(title, x=axes.flat[0].get_position().x0, y=1 - 0.22 / fig.get_figheight(), ha="left",
                 va="top", fontsize=16, weight="bold", color=INK)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.985, 1 - 0.15 / fig.get_figheight()),
               frameon=False, ncol=2, handlelength=3, columnspacing=1.5)
    fig.savefig(path, dpi=170, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved {path}", flush=True)


def distributions(product, data, path, *, by_cluster=False):
    truth, pred, split = data["ground_truth"], data["prediction"], data["split"]
    rows = K if by_cluster else 1
    fig, axes = plt.subplots(rows, 2, figsize=(13, 15 if by_cluster else 5),
                             sharex="row", sharey="row", squeeze=False)
    for i, row in enumerate(axes, 1):
        group = data["cluster"] == i if by_cluster else np.ones(len(split), dtype=bool)
        ref = truth[group & (split == "train")]
        # One absolute Scott bandwidth for both series and both columns of this row.
        bandwidth = ref.std(ddof=1) * len(ref) ** (-0.2)
        low = min(truth[group].min(), pred[group].min()) - 3.5 * bandwidth
        high = max(truth[group].max(), pred[group].max()) + 3.5 * bandwidth
        grid = np.linspace(low, high, 1024)
        for ax, (scope, mask) in zip(row, panels(split)):
            use = group & mask
            prefix = f"Cluster {i}   ·   " if by_cluster else ""
            ax.set_title(f"{prefix}{scope}   ·   n = {use.sum():,}", loc="left", pad=10)
            if use.sum() < MIN_KDE:
                ax.text(0.5, 0.5, "Too few samples for KDE", ha="center", transform=ax.transAxes)
                continue
            for values, name, color in ((truth, "Ground Truth", BLUE), (pred, "Prediction", ORANGE)):
                kde = KernelDensity(bandwidth=bandwidth).fit(values[use, None])
                density = np.exp(kde.score_samples(grid[:, None]))
                ax.fill_between(grid, density, color=color, alpha=0.09)
                ax.plot(grid, density, label=name, color=color, linewidth=2.1)
        row[0].set_xlim(low, high)
        row[0].set_ylim(bottom=0)
        if product == "fluxnet":
            # Keep the true density ticks while making the thin emission tail visible.
            upper = row[0].get_ylim()[1]
            ticks = MaxNLocator(5).tick_values(0, np.sqrt(upper)) ** 2
            row[0].set_yscale("function", functions=(np.sqrt, np.square))
            row[0].set_yticks(ticks[ticks <= upper])
            row[0].set_ylabel("Density (sqrt scale)")
        else:
            row[0].yaxis.set_major_locator(MaxNLocator(5))
            row[0].set_ylabel("Density")
    for ax in axes[-1]:
        ax.set_xlabel(f"Methane flux ({UNITS})")
    name = "Environmental clusters" if by_cluster else "Overall distribution"
    save_figure(fig, axes, f"{TASKS[product]}   /   {name}", path)


def scatter(product, data, path):
    truth, pred = data["ground_truth"], data["prediction"]
    low, high = min(truth.min(), pred.min()), max(truth.max(), pred.max())
    pad = (high - low) * 0.04
    limits = (low - pad, high + pad)
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), sharex=True, sharey=True)
    for ax, (scope, mask) in zip(axes, panels(data["split"])):
        ax.scatter(truth[mask], pred[mask], s=8, color=BLUE, alpha=0.34, linewidths=0)
        ax.plot(limits, limits, color=ORANGE, lw=1.8, ls="--", label="y = x")
        ax.set(xlim=limits, ylim=limits, aspect="equal", xlabel=f"Ground Truth ({UNITS})")
        ax.set_title(f"{scope}   ·   n = {mask.sum():,}", loc="left", pad=10)
    axes[0].set_ylabel(f"Prediction ({UNITS})")
    save_figure(fig, axes, f"{TASKS[product]}   /   Ground truth vs. prediction", path)


def main():
    config = load_config(CONFIG_PATH)
    plt.switch_backend("Agg")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#BCCBD4",
                         "axes.labelcolor": INK, "axes.labelpad": 8, "axes.titleweight": "bold",
                         "axes.titlecolor": INK, "axes.labelsize": 11, "text.color": INK,
                         "xtick.color": "#465B6C", "ytick.color": "#465B6C"})
    with threadpool_limits(limits=config["training"]["cpu_threads"]):
        for product in TASKS:
            output = ROOT / "outputs" / product
            output.mkdir(parents=True, exist_ok=True)
            data = load_predictions(config, product, output / "predictions.npz")
            distributions(product, data, output / "overall_distribution.png")
            scatter(product, data, output / "prediction_scatter.png")
            distributions(product, data, output / "cluster_distribution.png", by_cluster=True)


if __name__ == "__main__":
    main()

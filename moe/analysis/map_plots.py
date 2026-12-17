"""Plot NetCDF fields with fixed routing and persistent expert colors."""

from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from netCDF4 import Dataset
import numpy as np

from ..model import TARGET_TYPES
from .inference import expert_code, expert_color
from .plots import plt, save_figure


FLUX_LABEL = "mg CH₄ m⁻² d⁻¹"


def _draw(axis, values, lat, lon, support, **style):
    lat_edges = np.clip(np.r_[lat - support[0] / 2, lat[-1] + support[0] / 2], -90, 90)
    # Antimeridian bounds can select two disjoint longitude runs.
    splits = np.flatnonzero(np.diff(lon) > 1.01 * support[1]) + 1
    start = 0
    for centers in np.split(lon, splits):
        stop = start + len(centers)
        lon_edges = np.r_[centers - support[1] / 2, centers[-1] + support[1] / 2]
        mesh = axis.pcolormesh(lon_edges, lat_edges, values[:, start:stop], **style)
        start = stop
    axis.set(xlabel="Longitude (°)", ylabel="Latitude (°)")
    return mesh


def plot_maps(output, paths, lat, lon, support, ids, single_window, contribution_limit):
    def field(name, q, k=None, *, fill=np.nan):
        pieces = []
        for path in paths:
            with Dataset(path) as dataset:
                variable = dataset[name]
                index = (slice(None), slice(None), q)
                if variable.dimensions[0] == "time":
                    index = (0, *index)
                if k is not None:
                    index += (k,)
                pieces.append(variable[index].filled(fill))
        return np.concatenate(pieces)

    if contribution_limit is None:
        contribution_limit = max(
            np.nan_to_num(np.abs(field("mean_signed_contribution", q, k)), nan=0.).max(initial=0.)
            for q in range(len(TARGET_TYPES)) for k in range(len(ids))
        ) or 1.
    if not np.isfinite(contribution_limit) or contribution_limit <= 0:
        raise ValueError("Contribution color limit must be finite and positive")
    diverging = {"cmap": "RdBu_r", "vmin": -contribution_limit, "vmax": contribution_limit}
    cmap = ListedColormap([expert_color(name) for name in ids])
    norm = BoundaryNorm(np.arange(len(ids) + 1) - .5, cmap.N)
    for q, task in enumerate(TARGET_TYPES):
        dominant = [("dominant_expert_code", "Dominant expert")] if single_window else [
            ("dominant_by_mean_weight_code", "Largest mean weight"), ("dominant_by_frequency_code", "Most often dominant")]
        figure, axes = plt.subplots(1, len(dominant), squeeze=False, figsize=(5.4 * len(dominant), 4.5), layout="constrained")
        for axis, (name, title) in zip(axes[0], dominant):
            codes = field(name, q, fill=-1)
            selected = np.full(codes.shape, np.nan, dtype=np.float32)
            for k, key in enumerate(ids):
                selected[codes == expert_code(key)] = k
            _draw(axis, selected, lat, lon, support, cmap=cmap, norm=norm)
            axis.set_title(title)
        figure.legend(handles=[Patch(color=expert_color(key), label=key) for key in ids],
                      loc="outside lower center", ncol=min(4, len(ids)))
        figure.suptitle(task.title())
        save_figure(figure, output / f"{task}_dominant")

        figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for axis, (name, title) in zip(axes, (("mean_routing_entropy", "Routing entropy (nat)"),
                                              ("mean_normalized_entropy", "Normalized routing entropy"))):
            values = field(name, q)
            ceiling = 1. if "normalized" in name else (np.log(len(ids)) or 1.)
            mesh = _draw(axis, values, lat, lon, support, cmap="viridis", vmin=0, vmax=ceiling)
            axis.set_title(title)
            figure.colorbar(mesh, ax=axis)
        figure.suptitle(task.title())
        save_figure(figure, output / f"{task}_entropy")

        figure, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
        names = ("mean_base_physical", "mean_prediction_physical", "mean_total_contribution_physical")
        flux = [field(name, q) for name in names]
        magnitude = max(np.nan_to_num(np.abs(values), nan=0.).max(initial=0.) for values in flux) or 1.
        for axis, values, title in zip(axes, flux, ("Base contribution", "Final prediction", "Total expert contribution")):
            mesh = _draw(axis, values, lat, lon, support, cmap="RdBu_r", vmin=-magnitude, vmax=magnitude)
            axis.set_title(title)
        figure.colorbar(mesh, ax=axes, label=FLUX_LABEL)
        figure.suptitle(task.title())
        save_figure(figure, output / f"{task}_flux")

        for k, expert in enumerate(ids):
            figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
            weight = field("mean_routing_weight", q, k)
            mesh = _draw(axes[0], weight, lat, lon, support, cmap="viridis", vmin=0, vmax=1)
            figure.colorbar(mesh, ax=axes[0])
            axes[0].set_title("Routing weight" if single_window else "Mean routing weight")
            contribution = field("mean_signed_contribution", q, k)
            mesh = _draw(axes[1], contribution, lat, lon, support, **diverging)
            figure.colorbar(mesh, ax=axes[1], label=FLUX_LABEL, extend="both")
            axes[1].set_title("Weighted contribution" if single_window else "Mean signed contribution")
            figure.suptitle(f"{task.title()} · {expert}", color=expert_color(expert))
            save_figure(figure, output / f"{task}_expert_{k:03d}")

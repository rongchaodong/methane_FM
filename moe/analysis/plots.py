"""Static scientific plots shared by offline expert diagnostics."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_figure(figure, stem):
    stem = Path(stem)
    figure.savefig(stem.with_suffix(".png"), dpi=160, bbox_inches="tight")
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def matrix_plot(stem, values, ids, title, *, column_labels=None, xlabel=None, unit="", diverging=False):
    nrows, ncols = values.shape
    width = min(21, max(5, ncols * .27))
    figure, axis = plt.subplots(figsize=(width, max(3, .38 * nrows + 1.6)), layout="constrained")
    kwargs = {}
    if diverging:
        finite = np.abs(values[np.isfinite(values)])
        scale = max(finite.max(initial=0), 1e-12)
        kwargs = {"vmin": -scale, "vmax": scale, "cmap": "RdBu_r"}
    mesh = axis.imshow(values, aspect="auto", interpolation="none", **kwargs)
    axis.set_yticks(range(nrows), labels=ids)
    if column_labels is not None:
        axis.set_xticks(range(ncols), labels=column_labels, rotation=90, fontsize=7)
    axis.set(title=title, xlabel=xlabel)
    figure.colorbar(mesh, ax=axis, label=unit)
    save_figure(figure, stem)

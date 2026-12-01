"""Figures: error-rate curves, learned constellation and training history."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from e2e_phy.models.runtime import AutoencoderRuntime
from e2e_phy.simulation.metrics import Curve

_STYLES = {
    "autoencoder": {"color": "tab:red", "marker": "o", "linestyle": "-"},
    "cc_hard": {"color": "tab:blue", "marker": "s", "linestyle": "-"},
    "cc_soft": {"color": "tab:green", "marker": "^", "linestyle": "-"},
    "uncoded": {"color": "black", "marker": "", "linestyle": "--"},
}
_METRIC_LABELS = {
    "ber": "Bit Error Rate (BER)",
    "bler": "Block Error Rate (BLER)",
    "mer": "Message Error Rate (MER)",
}


def _save(figure: Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(figure)
    figure.savefig(path, dpi=130, bbox_inches="tight")
    return path


def plot_error_rates(curves: Sequence[Curve], metric: str, title: str, path: str | Path) -> Path | None:
    """Semi-logarithmic error-rate plot with 95 % intervals; points with a zero rate are omitted.

    Returns ``None`` when no curve has a positive value for ``metric``.
    """
    figure = Figure(figsize=(6.4, 4.8))
    axes = figure.subplots()
    drawn = False
    for curve in curves:
        rows = [(p.ebn0_db, p.value(metric), p.interval(metric)) for p in curve.points]
        rows = [(x, y, ci) for x, y, ci in rows if y is not None and y > 0]
        if not rows:
            continue
        x = np.array([r[0] for r in rows])
        y = np.array([r[1] for r in rows])
        style = _STYLES.get(curve.name, {"marker": "d", "linestyle": "-"})
        if curve.kind == "simulation":
            lower = np.array([max(y_i - ci[0], 0.0) for (_, y_i, ci) in rows])
            upper = np.array([max(ci[1] - y_i, 0.0) for (_, y_i, ci) in rows])
            # Keep the lower whisker on the logarithmic axis.
            lower = np.minimum(lower, 0.999 * y)
            axes.errorbar(x, y, yerr=[lower, upper], label=curve.label, capsize=2, markersize=4, linewidth=1.3, **style)
        else:
            axes.plot(x, y, label=curve.label, linewidth=1.3, **style)
        drawn = True
    if not drawn:
        return None
    axes.set_yscale("log")
    axes.set_xlabel("Eb/N0 (dB)")
    axes.set_ylabel(_METRIC_LABELS.get(metric, metric))
    axes.set_title(title)
    axes.grid(True, which="both", linestyle=":", linewidth=0.5)
    axes.legend(fontsize=8)
    return _save(figure, path)


def plot_constellation(runtime: AutoencoderRuntime, path: str | Path) -> Path:
    """Scatter of all ``M`` codewords on each of the ``n`` complex channel uses."""
    codebook = runtime.codebook
    n = runtime.system.n
    columns = min(n, 4)
    rows = -(-n // columns)
    figure = Figure(figsize=(3.2 * columns, 3.2 * rows), layout="constrained")
    grid = figure.subplots(rows, columns, squeeze=False)
    limit = 1.1 * float(np.abs(codebook).max())
    for use in range(rows * columns):
        axes = grid[use // columns][use % columns]
        if use >= n:
            axes.set_axis_off()
            continue
        axes.scatter(codebook[:, 2 * use], codebook[:, 2 * use + 1], s=6, alpha=0.6, color="tab:red")
        axes.set_xlim(-limit, limit)
        axes.set_ylim(-limit, limit)
        axes.set_aspect("equal")
        axes.axhline(0.0, color="gray", linewidth=0.5)
        axes.axvline(0.0, color="gray", linewidth=0.5)
        axes.set_title(f"channel use {use + 1}", fontsize=9)
        axes.set_xlabel("I", fontsize=8)
        axes.set_ylabel("Q", fontsize=8)
    figure.suptitle(f"Learned transmit symbols, M={runtime.system.M}, n={n}", fontsize=10)
    return _save(figure, path)


def plot_training_history(history: Sequence[dict[str, Any]], training_ebn0_db: float, path: str | Path) -> Path:
    """Training loss and BER at the training Eb/N0 against the epoch."""
    epochs = [record["epoch"] for record in history]
    figure = Figure(figsize=(6.4, 4.0))
    axes = figure.subplots()
    axes.plot(epochs, [record["loss"] for record in history], color="tab:blue", label="training loss")
    axes.set_xlabel("epoch")
    axes.set_ylabel("loss", color="tab:blue")
    axes.set_yscale("log")
    axes.grid(True, which="both", linestyle=":", linewidth=0.5)
    twin = axes.twinx()
    ber = [max(record["ber"], 1e-12) for record in history]
    twin.plot(epochs, ber, color="tab:red", label=f"BER at {training_ebn0_db:g} dB")
    twin.set_ylabel(f"BER at {training_ebn0_db:g} dB", color="tab:red")
    twin.set_yscale("log")
    axes.set_title("Training history")
    return _save(figure, path)

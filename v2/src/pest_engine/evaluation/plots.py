"""Evaluation figures (matplotlib object API with the Agg canvas: no GUI, no pyplot global state).

Colours: categorical slots in fixed order (blue, orange, aqua, ...), one-hue blue ramp for
heatmaps, text in neutral inks. Every function saves a PNG and returns its path.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DPI = 150


def _figure(width: float, height: float, nrows: int = 1, sharex: bool = False):
    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(nrows, 1, sharex=sharex, squeeze=False)[:, 0]
    return fig, axes


def _style(ax, grid: bool = True) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    ax.title.set_color(INK)
    if grid:
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)


def _legend(ax) -> None:
    leg = ax.legend(frameon=False, fontsize=8)
    for text in leg.get_texts():
        text.set_color(INK)


def _save(fig: Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor="white")
    return path


def _heatmap(ax, values: np.ndarray, labels: np.ndarray, row_names, col_names, fig: Figure) -> None:
    """Row-normalized heatmap (0..1) with per-cell text labels; ink flips to white on dark cells."""
    im = ax.imshow(values, cmap=SEQUENTIAL, vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(col_names)), col_names, rotation=45, ha="right")
    ax.set_yticks(range(len(row_names)), row_names)
    if labels is not None:
        size = 8 if max(values.shape) <= 12 else 6
        for (i, j), text in np.ndenumerate(labels):
            ax.text(j, i, text, ha="center", va="center", fontsize=size,
                    color="white" if values[i, j] > 0.55 else INK)
    _style(ax, grid=False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.ax.tick_params(colors=INK_2, labelsize=8)
    cbar.outline.set_visible(False)


def _row_normalize(counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float64)
    return counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0)


def plot_confusion_matrix(cm: Sequence[Sequence[int]], class_names: Sequence[str], path: str | Path,
                          title: str = "Confusion matrix (rows = true class, row-normalized)") -> Path:
    counts = np.asarray(cm, dtype=np.int64)
    frac = _row_normalize(counts)
    c = len(class_names)
    fig, (ax,) = _figure(max(5.0, 0.45 * c + 2.5), max(4.0, 0.45 * c + 1.8))
    labels = np.vectorize(lambda v: f"{v:.2f}".lstrip("0") if v > 0 else "")(frac) if c <= 25 else None
    _heatmap(ax, frac, labels, class_names, class_names, fig)
    ax.set_xlabel("Predicted species")
    ax.set_ylabel("True species")
    ax.set_title(title, fontsize=10)
    return _save(fig, path)


def _as_series(data: Mapping, key: str, default_label: str) -> dict:
    """Accept a single curve dict (has `key`) or a mapping label -> curve dict."""
    return {default_label: data} if key in data else dict(data)


def plot_reliability_diagram(reliabilities: Mapping, path: str | Path,
                             title: str = "Reliability diagram (known species)") -> Path:
    """`reliabilities`: label -> calibration_metrics(...)['reliability'] (or one such dict)."""
    series = _as_series(reliabilities, "bin_accuracy", "model")
    fig, (ax,) = _figure(4.8, 4.4)
    ax.plot([0, 1], [0, 1], linestyle="--", color=AXIS, linewidth=1.2, label="perfect calibration")
    for i, (label, rel) in enumerate(series.items()):
        pts = [(c, a) for c, a in zip(rel["bin_confidence"], rel["bin_accuracy"]) if c is not None and a is not None]
        if pts:
            x, y = zip(*pts)
            ax.plot(x, y, color=SERIES[i % len(SERIES)], linewidth=2, marker="o", markersize=5, label=str(label))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence (top-1 probability)")
    ax.set_ylabel("Accuracy")
    ax.set_title(title, fontsize=10)
    _style(ax)
    _legend(ax)
    return _save(fig, path)


def plot_risk_coverage(curves: Mapping, path: str | Path,
                       title: str = "Risk-coverage (known species, accept by confidence)") -> Path:
    """`curves`: label -> selective_metrics(...)['risk_coverage'] (or one such dict)."""
    series = _as_series(curves, "coverage", "model")
    fig, (ax,) = _figure(5.2, 4.0)
    for i, (label, cur) in enumerate(series.items()):
        if len(cur["coverage"]):
            ax.plot(cur["coverage"], cur["risk"], color=SERIES[i % len(SERIES)], linewidth=2, label=str(label))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Coverage (fraction accepted)")
    ax.set_ylabel("Risk (error rate among accepted)")
    ax.set_title(title, fontsize=10)
    _style(ax)
    if len(series) > 1:
        _legend(ax)
    return _save(fig, path)


def plot_ood_histograms(id_scores: np.ndarray, groups: Mapping[str, np.ndarray], threshold: float | None,
                        path: str | Path, method: str = "", id_label: str = "known") -> Path:
    """Small multiples: known (ID) score density vs each novel group, with the rejection threshold."""
    id_scores = np.asarray(id_scores, dtype=np.float64).reshape(-1)
    groups = {k: np.asarray(v, dtype=np.float64).reshape(-1) for k, v in groups.items() if len(v)}
    panels = list(groups.items()) or [(None, None)]
    everything = np.concatenate([id_scores, *groups.values()]) if (id_scores.size or groups) else np.zeros(1)
    lo, hi = float(np.min(everything)), float(np.max(everything))
    bins = np.linspace(lo, hi if hi > lo else lo + 1.0, 41)
    fig, axes = _figure(6.0, 2.2 * len(panels) + 0.6, nrows=len(panels), sharex=True)
    for ax, (name, scores) in zip(axes, panels):
        for color, label, data in ((SERIES[0], f"{id_label} (n={id_scores.size})", id_scores),
                                   (SERIES[1], f"{name} (n={0 if scores is None else scores.size})", scores)):
            if data is None or data.size == 0:
                continue
            ax.hist(data, bins=bins, density=True, histtype="stepfilled", color=color, alpha=0.3)
            ax.hist(data, bins=bins, density=True, histtype="step", color=color, linewidth=1.5, label=label)
        if threshold is not None:
            ax.axvline(threshold, color=INK, linestyle="--", linewidth=1.2, label=f"threshold {threshold:.4g}")
        ax.set_ylabel("Density")
        _style(ax)
        _legend(ax)
    axes[-1].set_xlabel(f"{method} score (higher = more like a known species)".strip())
    fig.suptitle(f"OOD score distributions{f' - {method}' if method else ''}", fontsize=10, color=INK)
    return _save(fig, path)


def plot_decision_matrix(decision_matrix: Mapping, path: str | Path,
                         title: str = "Decisions per category (row-normalized)") -> Path:
    """`decision_matrix`: open_set_metrics(...)['decision_matrix'] = {rows, cols, counts}."""
    rows, cols = list(decision_matrix["rows"]), list(decision_matrix["cols"])
    if not rows:
        raise ValueError("plot_decision_matrix: no categories to plot")
    counts = np.asarray(decision_matrix["counts"], dtype=np.int64).reshape(len(rows), len(cols))
    frac = _row_normalize(counts)
    labels = np.empty(counts.shape, dtype=object)
    for (i, j), n in np.ndenumerate(counts):
        labels[i, j] = f"{n}\n{frac[i, j]:.0%}" if n else "0"
    fig, (ax,) = _figure(6.4, 1.6 + 0.7 * len(rows))
    _heatmap(ax, frac, labels, rows, cols, fig)
    ax.set_xlabel("Decision")
    ax.set_ylabel("True category")
    ax.set_title(title, fontsize=10)
    return _save(fig, path)

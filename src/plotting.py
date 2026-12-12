"""Shared chart style and the figures used in the report and the app.

All charts are drawn on a light surface. The Streamlit theme in
.streamlit/config.toml is pinned to light as well, so a figure never ends up on
a dark background it was not designed for.

Colour roles (fixed, never cycled):
  series 1 blue   #257de0   series 2 orange #f47230   series 3 aqua #00b894
  diverging       blue <-> red (#257de0 / #ec4647) with a neutral grey midpoint
  sequential      one blue ramp, light -> dark
"""

from __future__ import annotations

from pathlib import Path

import sys

import matplotlib

# Scripts and the Streamlit server need a non-interactive backend; a Jupyter
# kernel has already chosen one that renders inline, so leave it alone there.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg", force=False)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"

SERIES = ["#257de0", "#f47230", "#00b894"]
POSITIVE = "#ec4647"   # pushes the default probability up
NEGATIVE = "#257de0"   # pushes the default probability down
NEUTRAL = "#9c9c9c"

BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#0e3d7e"]
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list("credlens_blue", BLUE_RAMP)

BASE_STYLE = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": TEXT_PRIMARY,
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.edgecolor": GRID,
    "axes.titlecolor": TEXT_PRIMARY,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "axes.grid": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "lines.linewidth": 2.0,
    "lines.markersize": 5,
    "font.size": 9.5,
    "figure.dpi": 130,
}


def apply_style() -> None:
    plt.rcParams.update(BASE_STYLE)


def save(fig, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------- model figures
def roc_curves(curves: dict[str, tuple], title: str = "ROC curves (held-out test set)"):
    """curves: {model_name: (fpr, tpr, auc)} - one line per model, legend required."""
    apply_style()
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    ax.plot([0, 1], [0, 1], color=NEUTRAL, linewidth=1.2, linestyle=(0, (4, 3)),
            label="Random (AUC 0.500)")
    for i, (name, (fpr, tpr, auc)) in enumerate(curves.items()):
        ax.plot(fpr, tpr, color=SERIES[i % len(SERIES)], label=f"{name} (AUC {auc:.3f})")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    return fig


def pr_curves(curves: dict[str, tuple], positive_rate: float,
              title: str = "Precision-recall curves (held-out test set)"):
    """curves: {model_name: (recall, precision, average_precision)}."""
    apply_style()
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    ax.axhline(positive_rate, color=NEUTRAL, linewidth=1.2, linestyle=(0, (4, 3)),
               label=f"Default rate ({positive_rate:.3f})")
    for i, (name, (recall, precision, ap)) in enumerate(curves.items()):
        ax.plot(recall, precision, color=SERIES[i % len(SERIES)],
                label=f"{name} (AP {ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right")
    return fig


def confusion_matrix_figure(matrix, class_names, title="Confusion matrix (test set)"):
    """Sequential blue ramp; counts are labelled so colour never carries the value alone."""
    apply_style()
    matrix = np.asarray(matrix, dtype=float)
    fig, ax = plt.subplots(figsize=(4.0, 3.6))
    ax.grid(False)
    shown = ax.imshow(matrix, cmap=SEQUENTIAL_CMAP, vmin=0, vmax=matrix.max())
    upper = matrix.max()
    for (row, col), value in np.ndenumerate(matrix):
        dark_cell = value > 0.6 * upper
        ax.text(col, row, f"{int(value):,}", ha="center", va="center",
                color="#ffffff" if dark_cell else TEXT_PRIMARY, fontsize=10)
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.colorbar(shown, ax=ax, shrink=0.8, label="Observations")
    return fig


def model_comparison_bars(names, cv_scores, test_scores,
                          title="ROC-AUC: cross-validation vs held-out test"):
    apply_style()
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    y = np.arange(len(names))
    height = 0.34
    ax.barh(y + height / 2 + 0.01, cv_scores, height=height,
            color=SERIES[0], label="Cross-validation (train)")
    ax.barh(y - height / 2 - 0.01, test_scores, height=height,
            color=SERIES[1], label="Held-out test")
    ax.set_yticks(y, names)
    ax.set_xlabel("ROC-AUC")
    ax.set_xlim(0.5, 1.0)
    ax.set_title(title)
    ax.legend(loc="lower right")
    for yi, value in zip(y + height / 2 + 0.01, cv_scores):
        ax.text(value + 0.004, yi, f"{value:.3f}", va="center", fontsize=8,
                color=TEXT_SECONDARY)
    for yi, value in zip(y - height / 2 - 0.01, test_scores):
        ax.text(value + 0.004, yi, f"{value:.3f}", va="center", fontsize=8,
                color=TEXT_SECONDARY)
    return fig


# --------------------------------------------------------- explanation figures
def signed_contribution_bars(labels, values, title, xlabel, subtitle=None):
    """Horizontal diverging bars: red raises the default probability, blue lowers it."""
    apply_style()
    order = np.argsort(np.abs(values))          # smallest at the bottom of the axis
    labels = [labels[i] for i in order]
    values = np.asarray([values[i] for i in order], dtype=float)
    colors = [POSITIVE if v > 0 else NEGATIVE for v in values]

    fig, ax = plt.subplots(figsize=(6.0, max(2.4, 0.34 * len(labels) + 1.0)))
    ax.barh(np.arange(len(values)), values, height=0.62, color=colors)
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=1.0)
    ax.set_yticks(np.arange(len(values)), labels)
    ax.set_xlabel(xlabel)
    ax.set_title(title, pad=20 if subtitle else 6)
    if subtitle:
        # Sits between the axes and the title, so the two never collide.
        ax.text(0.0, 1.012, subtitle, transform=ax.transAxes, fontsize=8.5,
                color=TEXT_SECONDARY, va="bottom")
    span = max(np.abs(values).max(), 1e-9)
    ax.set_xlim(-1.25 * span, 1.25 * span)
    for i, value in enumerate(values):
        offset = 0.02 * span * (1 if value >= 0 else -1)
        ax.text(value + offset, i, f"{value:+.4f}", va="center", fontsize=8,
                ha="left" if value >= 0 else "right", color=TEXT_SECONDARY)
    ax.grid(axis="y", visible=False)
    return fig


def shap_waterfall(labels, values, base_value, final_value, top_n=10,
                   title="SHAP waterfall (probability of default)"):
    """Baseline -> prediction, one step per feature; small features folded into 'Other'."""
    apply_style()
    values = np.asarray(values, dtype=float)
    order = np.argsort(-np.abs(values))
    keep = order[:top_n]
    rest = order[top_n:]
    steps = [(labels[i], float(values[i])) for i in keep]
    if len(rest) > 0:
        steps.append((f"{len(rest)} other features", float(values[rest].sum())))

    # Walk the steps once to find the horizontal extent before drawing.
    running, marks = float(base_value), [float(base_value)]
    for _, value in steps:
        running += value
        marks.append(running)
    marks += [float(final_value)]
    low, high = min(marks), max(marks)
    pad = max((high - low) * 0.18, 1e-4)
    left, right = low - pad, high + pad

    fig, ax = plt.subplots(figsize=(6.6, max(3.0, 0.38 * len(steps) + 1.6)))
    positions = np.arange(len(steps))[::-1]
    running = float(base_value)
    for pos, (label, value) in zip(positions, steps):
        color = POSITIVE if value > 0 else NEGATIVE
        ax.barh(pos, value, left=running, height=0.6, color=color)
        ax.plot([running + value, running + value], [pos - 0.5, pos + 0.5],
                color=NEUTRAL, linewidth=0.8)
        running += value

    ax.set_xlim(left, right)
    ax.set_ylim(-1.3, len(steps) - 0.3)
    ax.axvline(base_value, color=NEUTRAL, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.axvline(final_value, color=TEXT_PRIMARY, linewidth=1.4)

    def label_line(x, text, color, y_axes):
        fraction = (x - left) / (right - left)
        align = "left" if fraction < 0.5 else "right"
        offset = 0.012 if align == "left" else -0.012
        ax.annotate(text, xy=(fraction + offset, y_axes), xycoords="axes fraction",
                    ha=align, va="center", fontsize=8.5, color=color)

    label_line(base_value, f"baseline {base_value:.3f}", TEXT_SECONDARY, 0.985)
    label_line(final_value, f"prediction {final_value:.3f}", TEXT_PRIMARY, 0.02)

    ax.set_yticks(positions, [label for label, _ in steps])
    ax.set_xlabel("Probability of default")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    return fig


def distribution_hist(values, xlabel, title, bins=12, reference=None,
                      reference_label=None):
    apply_style()
    values = np.asarray(values, dtype=float)
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    ax.hist(values, bins=bins, color=SERIES[0], edgecolor=SURFACE, linewidth=1.2)
    if reference is not None:
        ax.axvline(reference, color=SERIES[1], linewidth=1.6,
                   label=reference_label or f"mean {reference:.3f}")
        ax.legend(loc="upper right")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Observations")
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    return fig


def agreement_counts(counts: dict, title="Top-3 feature agreement across test cases"):
    apply_style()
    keys = sorted(counts)
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.bar([str(k) for k in keys], [counts[k] for k in keys],
           width=0.6, color=SERIES[0])
    for i, k in enumerate(keys):
        ax.text(i, counts[k], f"{counts[k]}", ha="center", va="bottom",
                fontsize=9, color=TEXT_SECONDARY)
    ax.set_xlabel("Shared features in the two top-3 lists")
    ax.set_ylabel("Observations")
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    return fig


def fidelity_vs_agreement(fidelity, agreement,
                          title="LIME local fidelity vs LIME/SHAP agreement"):
    apply_style()
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    ax.scatter(fidelity, agreement, s=70, color=SERIES[0], alpha=0.75,
               edgecolor=SURFACE, linewidth=1.2)
    ax.set_xlabel("LIME weighted local fidelity (R2)")
    ax.set_ylabel("Top-3 agreement")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(title)
    return fig

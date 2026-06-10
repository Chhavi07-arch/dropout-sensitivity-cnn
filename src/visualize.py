"""
Presentation-ready visualizations.

Every function both *shows* the figure (so it renders inline in the notebook)
and *saves* a high-resolution PNG to ``outputs/`` so the report and slides can
reuse the exact same images. A single ``set_style`` call gives all plots a
consistent, clean look.
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import CONFIG, CONFUSION_DIR, GRAPHS_DIR, ExperimentConfig

# A colour-blind-friendly palette, one stable colour per dropout rate.
_PALETTE = sns.color_palette("colorblind")


def set_style() -> None:
    """Apply a consistent Seaborn theme used by every figure."""
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams["figure.dpi"] = 110
    plt.rcParams["savefig.dpi"] = 200
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["axes.titleweight"] = "bold"


def _color(rate: float, config: ExperimentConfig = CONFIG):
    """Stable colour for a dropout rate so it looks the same in every chart."""
    idx = list(config.dropout_rates).index(rate) if rate in config.dropout_rates else 0
    return _PALETTE[idx % len(_PALETTE)]


def _save(fig: plt.Figure, directory: str, filename: str) -> str:
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, filename)
    fig.savefig(path)
    return path


def _finish(fig: plt.Figure) -> None:
    """Display the figure inline (notebook) or close it (headless script).

    On a non-interactive backend such as ``Agg`` (used by ``run_experiments.py``)
    calling ``plt.show()`` either warns or, on the macOS GUI backend, *blocks*
    waiting for the window to be closed. So we only ``show()`` on interactive
    backends (e.g. the notebook's inline backend) and otherwise just close the
    figure to free memory. Either way the PNG has already been saved by ``_save``.
    """
    backend = matplotlib.get_backend().lower()
    if "agg" in backend:  # headless / non-interactive
        plt.close(fig)
    else:                 # notebook inline, or an interactive GUI backend
        plt.show()
        plt.close(fig)


# --------------------------------------------------------------------------- #
# Learning curves
# --------------------------------------------------------------------------- #
def plot_curves(
    results: Dict[float, Dict],
    metric: str = "accuracy",
    config: ExperimentConfig = CONFIG,
    save: bool = True,
) -> str:
    """Overlay train (solid) vs validation (dashed) curves for every model.

    ``metric`` is ``"accuracy"`` or ``"loss"``. Plotting all dropout rates on
    one axis makes the regularization effect jump out: low-dropout curves have
    the widest train/val divergence.
    """
    val_key = f"val_{metric}"
    fig, ax = plt.subplots(figsize=(11, 6.5))

    for rate in sorted(results):
        hist = results[rate]["history"]
        c = _color(rate, config)
        epochs = range(1, len(hist[metric]) + 1)
        ax.plot(epochs, hist[metric], color=c, linewidth=2.2,
                label=f"dropout {rate} — train")
        ax.plot(epochs, hist[val_key], color=c, linewidth=2.2, linestyle="--",
                label=f"dropout {rate} — val")

    ax.set_xlabel("Epoch")
    ax.set_ylabel(metric.capitalize())
    ax.set_title(f"Training vs Validation {metric.capitalize()} across dropout rates")
    ax.legend(fontsize=10, ncol=2, framealpha=0.9)
    fig.tight_layout()

    path = ""
    if save:
        path = _save(fig, GRAPHS_DIR, f"curves_{metric}.png")
    _finish(fig)
    return path


def plot_curves_grid(
    results: Dict[float, Dict],
    config: ExperimentConfig = CONFIG,
    save: bool = True,
) -> str:
    """A 2x2 small-multiples grid: one accuracy panel per dropout rate.

    Easier to read the per-model overfitting story than a single busy axis;
    the shaded region between curves is the generalization gap made visible.
    """
    rates = sorted(results)
    n = len(rates)
    cols = 2
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(13, 5.5 * rows), squeeze=False)

    for ax, rate in zip(axes.flat, rates):
        hist = results[rate]["history"]
        epochs = range(1, len(hist["accuracy"]) + 1)
        ax.plot(epochs, hist["accuracy"], color="#2c7fb8", linewidth=2.4, label="train")
        ax.plot(epochs, hist["val_accuracy"], color="#de2d26", linewidth=2.4,
                linestyle="--", label="validation")
        ax.fill_between(epochs, hist["accuracy"], hist["val_accuracy"],
                        color="grey", alpha=0.15)
        ax.set_title(f"Dropout = {rate}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.legend(fontsize=11)

    # Hide any unused panels.
    for ax in axes.flat[n:]:
        ax.axis("off")

    fig.suptitle("Per-model accuracy: train vs validation (gap shaded)",
                 fontsize=18, fontweight="bold")
    fig.tight_layout()

    path = ""
    if save:
        path = _save(fig, GRAPHS_DIR, "curves_accuracy_grid.png")
    _finish(fig)
    return path


# --------------------------------------------------------------------------- #
# Summary bar / line charts
# --------------------------------------------------------------------------- #
def plot_accuracy_comparison(
    table: pd.DataFrame, save: bool = True
) -> str:
    """Grouped bar chart of train / val / test accuracy per dropout rate."""
    fig, ax = plt.subplots(figsize=(11, 6.5))
    plot_df = table[["Train Acc", "Val Acc", "Test Acc"]]
    plot_df.plot(kind="bar", ax=ax, width=0.78,
                 color=["#4c72b0", "#dd8452", "#55a868"])
    ax.set_ylim(0.9, 1.001)
    ax.set_xlabel("Dropout rate")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy comparison across dropout rates")
    ax.legend(title="Split")
    ax.tick_params(axis="x", rotation=0)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    fig.tight_layout()

    path = ""
    if save:
        path = _save(fig, GRAPHS_DIR, "accuracy_comparison.png")
    _finish(fig)
    return path


def plot_generalization_gap(table: pd.DataFrame, save: bool = True) -> str:
    """Bar chart of the generalization gap (train - val accuracy)."""
    fig, ax = plt.subplots(figsize=(10, 6))
    gaps = table["Gen. Gap"]
    colors = sns.color_palette("rocket_r", len(gaps))
    bars = ax.bar([str(i) for i in gaps.index], gaps.values, color=colors)
    ax.bar_label(bars, fmt="%.4f", padding=3)
    ax.set_xlabel("Dropout rate")
    ax.set_ylabel("Generalization gap (train - val accuracy)")
    ax.set_title("Overfitting shrinks as dropout increases")
    fig.tight_layout()

    path = ""
    if save:
        path = _save(fig, GRAPHS_DIR, "generalization_gap.png")
    _finish(fig)
    return path


def plot_convergence(table: pd.DataFrame, save: bool = True) -> str:
    """Line chart of epochs needed to converge vs dropout rate."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(table.index.astype(str), table["Epochs→Converge"],
            marker="o", markersize=11, linewidth=2.5, color="#8172b3")
    for x, y in zip(table.index.astype(str), table["Epochs→Converge"]):
        ax.annotate(str(y), (x, y), textcoords="offset points",
                    xytext=(0, 12), ha="center", fontsize=12)
    ax.set_xlabel("Dropout rate")
    ax.set_ylabel("Epochs to reach 99% of best val-accuracy")
    ax.set_title("Convergence speed vs dropout rate")
    fig.tight_layout()

    path = ""
    if save:
        path = _save(fig, GRAPHS_DIR, "convergence_speed.png")
    _finish(fig)
    return path


# --------------------------------------------------------------------------- #
# Confusion matrix & error analysis
# --------------------------------------------------------------------------- #
def plot_confusion(
    cm: np.ndarray,
    dropout_rate: float,
    normalize: bool = False,
    save: bool = True,
) -> str:
    """Heatmap of a confusion matrix for a single model."""
    title_extra = "(normalized)" if normalize else "(counts)"
    data = cm.astype("float") / cm.sum(axis=1, keepdims=True) if normalize else cm
    fmt = ".2f" if normalize else "d"

    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues", cbar=True,
                square=True, ax=ax, annot_kws={"size": 9})
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion matrix — dropout {dropout_rate} {title_extra}")
    fig.tight_layout()

    path = ""
    if save:
        suffix = "norm" if normalize else "counts"
        tag = CONFIG.tag(dropout_rate)
        path = _save(fig, CONFUSION_DIR, f"confusion_{tag}_{suffix}.png")
    _finish(fig)
    return path


def plot_misclassified(
    result: Dict,
    splits,
    n: int = 12,
    save: bool = True,
) -> str:
    """Gallery of misclassified test digits (true vs predicted)."""
    (_, _), (_, _), (x_test, _) = splits
    y_true = result["y_true"]
    y_pred = result["y_pred"]
    y_prob = result["y_prob"]

    wrong = np.where(y_true != y_pred)[0]
    # Show the most *confident* mistakes first — these are the interesting ones.
    wrong = wrong[np.argsort(-y_prob[wrong].max(axis=1))][:n]

    cols = 4
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.8 * rows),
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, idx in zip(axes.flat, wrong):
        ax.imshow(x_test[idx].squeeze(), cmap="gray")
        conf = y_prob[idx].max()
        ax.set_title(f"true {y_true[idx]} / pred {y_pred[idx]}\n(p={conf:.2f})",
                     fontsize=10, color="#b30000")

    fig.suptitle(f"Most confident misclassifications — dropout "
                 f"{result['dropout_rate']}", fontsize=15, fontweight="bold")
    fig.tight_layout()

    path = ""
    if save:
        tag = CONFIG.tag(result["dropout_rate"])
        path = _save(fig, GRAPHS_DIR, f"misclassified_{tag}.png")
    _finish(fig)
    return path


# --------------------------------------------------------------------------- #
# Robustness
# --------------------------------------------------------------------------- #
def plot_robustness(
    robustness: Dict[float, Dict[float, float]],
    save: bool = True,
    config: ExperimentConfig = CONFIG,
) -> str:
    """Test accuracy vs Gaussian-noise level, one line per dropout rate.

    ``robustness`` maps dropout_rate -> {noise_std: test_accuracy}.
    """
    fig, ax = plt.subplots(figsize=(11, 6.5))
    for rate in sorted(robustness):
        noise_levels = sorted(robustness[rate])
        accs = [robustness[rate][n] for n in noise_levels]
        ax.plot(noise_levels, accs, marker="o", linewidth=2.4,
                color=_color(rate, config), label=f"dropout {rate}")
    ax.set_xlabel("Gaussian noise std (σ)")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Robustness to input noise across dropout rates")
    ax.legend(title="Dropout")
    fig.tight_layout()

    path = ""
    if save:
        path = _save(fig, GRAPHS_DIR, "robustness_noise.png")
    _finish(fig)
    return path


def plot_noise_examples(
    splits,
    noise_levels=(0.0, 0.2, 0.5, 0.7),
    save: bool = True,
) -> str:
    """Show one digit at increasing noise levels so the σ values feel concrete."""
    from .robustness import add_gaussian_noise

    (_, _), (_, _), (x_test, _) = splits
    img = x_test[0:1]
    fig, axes = plt.subplots(1, len(noise_levels),
                             figsize=(3 * len(noise_levels), 3.2))
    for ax, sigma in zip(axes, noise_levels):
        noisy = add_gaussian_noise(img, sigma)[0].squeeze()
        ax.imshow(noisy, cmap="gray")
        ax.set_title(f"σ = {sigma}")
        ax.axis("off")
    fig.suptitle("Effect of additive Gaussian noise on a test digit",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()

    path = ""
    if save:
        path = _save(fig, GRAPHS_DIR, "noise_examples.png")
    _finish(fig)
    return path

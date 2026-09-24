"""Matplotlib figures for the notebooks and README.

Conventions: one y-axis per chart, thin lines, a legend whenever there is more
than one series, and a fixed colour per role (blue = training / model,
orange = validation / prediction). Every function can save to a PNG for the README.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1f1f1e", "#6b6a64", "#e4e3dc"


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)


def _save(fig, save_to):
    if save_to:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_to, dpi=150, bbox_inches="tight")


def plot_history(history: pd.DataFrame, title: str, metric: str = "loss",
                 ylabel: str = "Loss (MSE, normalized)", save_to=None):
    """Training vs validation curve from a history.csv dataframe."""
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    epochs = np.arange(1, len(history) + 1)
    ax.plot(epochs, history[metric], color=BLUE, linewidth=2, label="Training")
    ax.plot(epochs, history[f"val_{metric}"], color=ORANGE, linewidth=2, label="Validation")
    best = int(np.argmin(history["val_loss"])) + 1
    ax.axvline(best, color=MUTED, linewidth=1, linestyle=":")
    ax.annotate(f"best val epoch = {best}", (best, ax.get_ylim()[1]), color=MUTED,
                fontsize=8, ha="left", va="top", xytext=(4, -4), textcoords="offset points")
    _style(ax, title, "Epoch", ylabel)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False)
    _save(fig, save_to)
    return fig


def plot_forecast_examples(model, dataset, target_col: int, lead_steps: int,
                           n: int = 3, title: str = "Single-step forecasts", save_to=None):
    """Like the example's `show_plot`: input history, true future value, prediction.

    lead_steps: distance from the last input point to the label, in *sampled*
    steps (i.e. label_lead_rows / step).
    """
    x, y = next(iter(dataset))
    preds = model(x[:n], training=False).numpy()[:, 0]
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for i, ax in enumerate(axes):
        hist = x[i, :, target_col].numpy()
        t = np.arange(-len(hist) + 1, 1)
        ax.plot(t, hist, color=MUTED, linewidth=1.2, label="History (input)")
        ax.plot(lead_steps, float(y[i, 0]), "x", color=BLUE, markersize=9, markeredgewidth=2, label="True future")
        ax.plot(lead_steps, preds[i], "o", color=ORANGE, markersize=8, label="Prediction")
        _style(ax, f"Window {i + 1}", "Sampled step (0 = last input)", "Temperature (normalized)" if i == 0 else "")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    _save(fig, save_to)
    return fig


def plot_benchmark(summary: pd.DataFrame, metric: str, title: str, xlabel: str,
                   reference: float | None = None, reference_label: str = "Naive baseline",
                   save_to=None):
    """Horizontal bars (mean over seeds) with std error bars, one per experiment."""
    names = list(summary.index)
    means = summary[f"{metric} (mean)"].values
    stds = summary[f"{metric} (std)"].fillna(0).values
    fig, ax = plt.subplots(figsize=(6.5, 0.55 * len(names) + 1.4))
    ypos = np.arange(len(names))[::-1]
    ax.barh(ypos, means, height=0.55, color=BLUE, xerr=stds,
            error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3})
    pad = 0.02 * float(np.max(means + stds))
    for yp, m, sd in zip(ypos, means, stds):
        ax.text(m + sd + pad, yp, f"{m:.3f}", color=INK, fontsize=8, ha="left", va="center")
    ax.set_xlim(0, float(np.max(means + stds)) * 1.15)
    if reference is not None:
        ax.axvline(reference, color=ORANGE, linewidth=1.5, linestyle="--", label=reference_label)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_yticks(ypos, names)
    _style(ax, title, xlabel, "")
    _save(fig, save_to)
    return fig

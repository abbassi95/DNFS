"""Number of features above the threshold per epoch on the synthetic data."""

import numpy as np

from .. import colors as c
from .. import style
from .. import typography as ty
from ..data import TASKS, load_npz
from ..export import save_figure


def settling_epochs(counts, size=4):
    """First epoch from which a run stays at ``size`` until the end, for runs that do."""
    epochs = []
    for run in counts:
        other = np.flatnonzero(run != size)
        last = other[-1] if len(other) else -1
        if last < len(run) - 1:
            epochs.append(last + 2)
    return epochs


def convergence(output=None):
    """Mean and range over ten seeds, one panel per task."""
    data = load_npz("synthetic_masks_seeds15-24.npz")
    fig = style.figure(5.5)
    axes = fig.subplots(2, 2, sharex=True, sharey=True,
                        gridspec_kw=dict(left=0.065, right=0.985, top=0.825, bottom=0.097,
                                         hspace=0.42, wspace=0.10))
    for ax, task, letter in zip(axes.flat, TASKS, "abcd"):
        counts = (data[task.key] > task.threshold).sum(axis=1)
        epochs = np.arange(1, counts.shape[1] + 1)
        ax.axhline(4, color=c.INK_SECONDARY, lw=1, ls=(0, (5, 3)), zorder=2)
        ax.fill_between(epochs, counts.min(0), counts.max(0), color=c.SELECTION, alpha=0.18,
                        lw=0, zorder=3)
        ax.plot(epochs, counts.mean(0), color=c.SELECTION, zorder=4)
        settled = settling_epochs(counts)
        ax.text(396, 9.7, f"{len(settled)} of {len(counts)} runs stay at 4 to the end,\n"
                f"from epoch {np.median(settled):.0f} on (median)", ha="right", va="top",
                fontsize=ty.NOTE, color=c.INK_SECONDARY, linespacing=1.15)
        style.panel_label(ax, letter, f"{task.title} ($\\lambda$ = {task.factor:g}, "
                                      f"$\\delta$ = {task.threshold:g})")
        ax.set_ylim(0, 10.4)
        ax.set_xlim(0, 401)
        ax.set_yticks([0, 2, 4, 6, 8, 10])
        ax.set_xticks([1, 100, 200, 300, 400])
        ax.grid(axis="y")
    for ax in axes[:, 0]:
        ax.set_ylabel("features above $\\delta$")
    for ax in axes[1]:
        ax.set_xlabel("epoch")
    axes[0, 0].annotate("4 = size of an optimal subset", (150, 4), xytext=(0, -5),
                        textcoords="offset points", va="top", fontsize=ty.NOTE,
                        color=c.INK_SECONDARY)
    style.heading(fig, "Number of features in use during training",
                  "Synthetic data, seeds 15 to 24. Line: mean of ten runs. "
                  "Band: smallest to largest value, not a confidence interval.")
    return save_figure(fig, "convergence", output)

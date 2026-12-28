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
    """How many of the ten runs use how many features, at every epoch, one panel per task."""
    data = load_npz("synthetic_masks_seeds15-24.npz")
    fig = style.figure(5.3)
    axes = fig.subplots(2, 2, sharex=True, sharey=True,
                        gridspec_kw=dict(left=0.065, right=0.905, top=0.80, bottom=0.092,
                                         hspace=0.36, wspace=0.08))
    for ax, task, letter in zip(axes.flat, TASKS, "abcd"):
        counts = (data[task.key] > task.threshold).sum(axis=1)
        runs = np.stack([(counts == n).sum(axis=0) for n in range(11)])
        mesh = ax.pcolormesh(np.arange(0.5, counts.shape[1] + 1), np.arange(-0.5, 11), runs,
                             cmap=c.MASK_MAP, vmin=0, vmax=10, linewidth=0, rasterized=True)
        for y in (3.5, 4.5):
            ax.axhline(y, color=c.INK, lw=0.7, zorder=3)
        settled = settling_epochs(counts)
        ax.text(396, 2.2, f"{len(settled)} of {len(counts)} runs stay at 4 to the end,\n"
                f"from epoch {np.median(settled):.0f} on (median)", ha="right", va="top",
                fontsize=ty.NOTE, color=c.INK_SECONDARY, linespacing=1.15)
        style.panel_label(ax, letter, f"{task.title} ($\\lambda$ = {task.factor:g}, "
                                      f"$\\delta$ = {task.threshold:g})", dy=6)
        ax.set_ylim(-0.5, 10.5)
        ax.set_xlim(0.5, 400.5)
        ax.set_yticks([0, 2, 4, 6, 8, 10])
        ax.set_xticks([1, 100, 200, 300, 400])
        ax.tick_params(axis="y", length=0)
        for label in ax.get_yticklabels():
            if label.get_text() == "4":
                label.set(color=c.INK, fontweight="semibold")
        ax.spines["left"].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("features above $\\delta$")
    for ax in axes[1]:
        ax.set_xlabel("epoch")
    bar = fig.colorbar(mesh, cax=fig.add_axes((0.925, 0.092, 0.014, 0.708)), ticks=[0, 5, 10])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    bar.ax.set_ylabel("number of runs", labelpad=2)
    style.heading(fig, "Most runs settle at four features, the size of an optimal subset",
                  "Synthetic data, ten runs per task (seeds 15 to 24). Colour: number of runs that "
                  "use this many features in an epoch. Outlined row: four features.")
    return save_figure(fig, "convergence", output)

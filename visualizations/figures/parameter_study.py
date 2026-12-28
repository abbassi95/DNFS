"""Share of optimal subsets over lambda and delta."""

import matplotlib.pyplot as plt
import numpy as np

from .. import colors as c
from .. import style
from .. import typography as ty
from ..data import TASKS, load_csv
from ..export import save_figure


def parameter_study(output=None):
    """One heatmap per synthetic task, all on the same colour scale."""
    rows = [r for r in load_csv("sweep_seeds0-14.csv") if r["p"] == 0.75]
    fig = style.figure(7.0)
    axes = fig.subplots(2, 2, sharex=True, gridspec_kw=dict(
        left=0.075, right=0.955, top=0.835, bottom=0.075, hspace=0.2, wspace=0.24))
    for ax, task, letter in zip(axes.flat, TASKS, "abcd"):
        cells = {(r["lambda"], r["delta"]): r for r in rows if r["task"] == task.key}
        factors = sorted({k[0] for k in cells})
        deltas = sorted({k[1] for k in cells})
        share = np.array([[100 * cells[f, d]["optimal"] for d in deltas] for f in factors])
        mesh = ax.pcolormesh(share, cmap=c.MASK_MAP, vmin=0, vmax=100, edgecolors="white",
                             linewidth=1.5)
        for i, j in np.ndindex(share.shape):
            value = share[i, j]
            ax.text(j + 0.5, i + 0.47, f"{value:.0f}", ha="center", va="center",
                    fontsize=ty.NOTE, color=c.readable_on(c.MASK_MAP(value / 100)[:3])
                    if value > 0 else c.INACTIVE_LINE)
        i, j = factors.index(task.factor), deltas.index(task.threshold)
        ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False, ec=c.SELECTED, lw=2.8, zorder=6,
                                   clip_on=False))
        for i, f in enumerate(factors):
            runs = int(cells[f, deltas[0]]["runs"])
            ax.text(len(deltas) + 0.12, i + 0.47, f"{runs}", va="center", fontsize=ty.NOTE,
                    color=c.INK if runs == 15 else c.INK_SECONDARY,
                    fontweight="semibold" if runs == 15 else "normal")
        ax.text(len(deltas) + 0.12, len(factors) + 0.17, "runs", fontsize=ty.NOTE,
                color=c.INK_SECONDARY, va="bottom")
        ax.set_xticks(np.arange(len(deltas)) + 0.5, [f"{d:g}" for d in deltas])
        ax.set_yticks(np.arange(len(factors)) + 0.5, [f"{f:g}" for f in factors])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        style.panel_label(ax, letter, task.title, dy=6)
    for ax in axes[1]:
        ax.set_xlabel(r"threshold $\delta$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\lambda$", rotation=0, labelpad=7, fontsize=ty.TITLE + 1)
    height = fig.get_figheight()
    y = 1 - 0.36 / height
    bar = fig.colorbar(mesh, cax=fig.add_axes((0.765, y, 0.16, 0.11 / height)),
                       orientation="horizontal", ticks=[])
    bar.outline.set_edgecolor(c.INACTIVE)
    bar.outline.set_linewidth(0.6)
    fig.text(0.758, y + 0.055 / height, "0", ha="right", va="center", fontsize=ty.NOTE)
    fig.text(0.932, y + 0.055 / height, "100 %", ha="left", va="center", fontsize=ty.NOTE)
    style.heading(fig, r"Good settings of $\lambda$ and $\delta$ depend on the task",
                  "Percent of the runs that give an optimal subset (seeds 0 to 14, p = 0.75). "
                  "Amber: default setting of the scripts.\nRows have 5 or 15 runs, so one run "
                  "changes a value by 20 or 7 points.")
    return save_figure(fig, "parameter_study", output)

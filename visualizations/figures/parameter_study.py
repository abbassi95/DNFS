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
    fig = style.figure(8.3)
    axes = fig.subplots(2, 2, gridspec_kw=dict(left=0.07, right=0.95, top=0.855, bottom=0.115,
                                               hspace=0.33, wspace=0.24))
    for ax, task, letter in zip(axes.flat, TASKS, "abcd"):
        cells = {(r["lambda"], r["delta"]): r for r in rows if r["task"] == task.key}
        factors = sorted({k[0] for k in cells})
        deltas = sorted({k[1] for k in cells})
        share = np.array([[100 * cells[f, d]["optimal"] for d in deltas] for f in factors])
        mesh = ax.pcolormesh(share, cmap=c.MASK_MAP, vmin=0, vmax=100, edgecolors="white",
                             linewidth=1.5)
        for i, j in np.ndindex(share.shape):
            value = share[i, j]
            ax.text(j + 0.5, i + 0.48, f"{value:.0f}", ha="center", va="center",
                    fontsize=ty.NOTE, color="white" if value > 62 else
                    c.INK if value > 0 else c.INACTIVE_LINE)
        i, j = factors.index(task.factor), deltas.index(task.threshold)
        ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False, ec=c.INK, lw=3.6, zorder=5,
                                   clip_on=False))
        ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False, ec=c.SELECTED, lw=2.2, zorder=6,
                                   clip_on=False))
        for i, f in enumerate(factors):
            ax.text(len(deltas) + 0.12, i + 0.48, f"{cells[f, deltas[0]]['runs']:.0f}",
                    va="center", fontsize=ty.SMALL, color=c.INK_SECONDARY)
        ax.text(len(deltas) + 0.12, len(factors) + 0.12, "runs", fontsize=ty.SMALL,
                color=c.INK_SECONDARY, va="bottom")
        ax.set_xticks(np.arange(len(deltas)) + 0.5, [f"{d:g}" for d in deltas])
        ax.set_yticks(np.arange(len(factors)) + 0.5, [f"{f:g}" for f in factors])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel(r"threshold $\delta$")
        ax.set_ylabel(r"$\lambda$", rotation=0, labelpad=8)
        style.panel_label(ax, letter, task.title)
    bar = fig.colorbar(mesh, cax=fig.add_axes((0.33, 0.038, 0.36, 0.014)),
                       orientation="horizontal", ticks=[0, 25, 50, 75, 100])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=ty.TICK)
    fig.text(0.315, 0.045, "optimal subsets (%)", ha="right", va="center", fontsize=ty.LABEL)
    style.heading(fig, r"Runs with an optimal subset, for each $\lambda$ and $\delta$",
                  "Percent of the runs on seeds 0 to 14 (p = 0.75). Outlined: default setting of "
                  "the scripts. The rows have 5 or 15 runs, so\none run changes a cell by 20 or "
                  "7 points.")
    return save_figure(fig, "parameter_study", output)

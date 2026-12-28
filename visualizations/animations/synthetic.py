"""Mask values of the ten synthetic features during training, for the four tasks."""

import numpy as np
from matplotlib.lines import Line2D

from .. import colors as c
from .. import style
from .. import typography as ty
from ..data import FEATURES, NOISE, PAIRS, TASKS, load_npz
from ..drawing import ramp

GROUPS = [*PAIRS, tuple(NOISE)]
FLOOR = 1e-3
TRAINING, HOLD = 9.0, 3.5


def epoch_at(time, epochs, duration, power=2.0):
    """Epoch shown at ``time``; early epochs, where most changes happen, run slower."""
    u = np.clip(time / duration, 0, 1)
    return 1 + int(round((epochs - 1) * u ** power))


class SyntheticScene:
    """Four panels with the same logarithmic axis; amber marks features above delta."""

    duration = TRAINING + HOLD
    size = (ty.WIDTH, 5.9)

    def __init__(self):
        data = load_npz("synthetic_masks_seeds15-24.npz")
        self.masks = {task.key: data[task.key][0] for task in TASKS}  # seed 15
        self.position, x = {}, 0.0
        for group in GROUPS:
            for i in group:
                self.position[i] = x
                x += 1
            x += 0.7
        self.right = x - 0.7 - 1

    def draw(self, time):
        """Return the figure at ``time`` seconds."""
        epoch = epoch_at(time, 400, TRAINING)
        final = ramp(time, TRAINING, TRAINING + 0.5)
        fig = style.figure(self.size[1])
        axes = fig.subplots(2, 2, sharey=True, gridspec_kw=dict(
            left=0.098, right=0.985, top=0.80, bottom=0.085, hspace=0.62, wspace=0.09))
        for ax, task, letter in zip(axes.flat, TASKS, "abcd"):
            values = self.masks[task.key][:, epoch - 1]
            for i, x in self.position.items():
                on = values[i] > task.threshold
                y = max(values[i], FLOOR)
                ax.plot([x, x], [FLOOR, y], color=c.SELECTED if on else c.INACTIVE, lw=5,
                        solid_capstyle="butt", zorder=2)
                ax.plot(x, y, "o", ms=8, mfc=c.SELECTED if on else "white",
                        mec=c.INK if on else c.INACTIVE_LINE, mew=0.9, zorder=4, clip_on=False)
                ax.annotate(FEATURES[i], (x, 0), xycoords=("data", "axes fraction"),
                            xytext=(0, -6), textcoords="offset points", ha="center", va="top",
                            fontsize=ty.LABEL,
                            color=c.INK if on else c.INACTIVE_LINE)
            for k, group in enumerate(GROUPS):
                a, b = self.position[group[0]] - 0.4, self.position[group[1]] + 0.4
                ax.plot([a, b], [-0.185] * 2, color=c.INACTIVE_LINE, lw=0.8, clip_on=False,
                        transform=ax.get_xaxis_transform())
                ax.text((a + b) / 2, -0.20, "pair" if k < 4 else "noise", transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=ty.SMALL, color=c.INK_SECONDARY)
            ax.axhline(task.threshold, color=c.INK_SECONDARY, lw=1, ls=(0, (5, 3)), zorder=3)
            ax.text(self.right + 2.35, task.threshold * 1.12, rf"$\delta$ = {task.threshold:g}",
                    ha="right", va="bottom", fontsize=ty.NOTE, color=c.INK_SECONDARY)
            ax.set_yscale("log")
            ax.set_ylim(FLOOR, 1.35)
            ax.set_yticks([0.001, 0.01, 0.1, 1], [r"$\leq$ 0.001", "0.01", "0.1", "1"])
            ax.minorticks_off()
            ax.set_xlim(-0.75, self.right + 2.4)
            ax.set_xticks([])
            ax.grid(axis="y")
            ax.spines["bottom"].set_color(c.INACTIVE)
            style.panel_label(ax, letter, task.title)
            count = int(np.sum(values > task.threshold))
            ax.annotate(f"{count} above $\\delta$", (1, 1), xycoords="axes fraction",
                        xytext=(0, 8), textcoords="offset points", ha="right", va="bottom",
                        fontsize=ty.LABEL)
        for ax in axes[:, 0]:
            ax.set_ylabel("mask value (log scale)", labelpad=3)
        style.heading(fig, "Mask values during training on the synthetic data",
                      "One run per task (seed 15). A subset is optimal if it has one feature of "
                      "every pair and no noise feature.")
        height = self.size[1]
        fig.text(0.985, 1 - 0.10 / height, f"epoch {epoch} of 400", ha="right", va="top",
                 fontsize=ty.TITLE)
        x0, y0 = 0.835, 1 - 0.32 / height
        for width, color in [(0.15, c.GRID), (0.15 * epoch / 400, c.INK_SECONDARY)]:
            fig.add_artist(Line2D(
                [x0, x0 + width], [y0, y0], color=color, lw=2, solid_capstyle="butt"))
        if final > 0:
            fig.text(0.0125, 1 - 0.50 / height, "At the end every task keeps one feature of each "
                     "pair, and no noise feature.", fontsize=ty.LABEL, va="top", alpha=final)
        return fig

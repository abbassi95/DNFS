"""How often each feature is selected over ten seeds."""

import matplotlib.pyplot as plt
import numpy as np

from .. import colors as c
from .. import style
from .. import typography as ty
from ..data import FEATURES, NOISE, PAIRS, TASKS, load_npz, select_features
from ..export import save_figure

GROUPS = [*PAIRS, tuple(NOISE)]


def synthetic_counts():
    """Number of runs (of ten) that select each feature, as an array tasks x features."""
    data = load_npz("synthetic_masks_seeds15-24.npz")
    counts = np.zeros((len(TASKS), 10), int)
    for row, task in enumerate(TASKS):
        for masks in data[task.key]:
            counts[row, select_features(masks, task.threshold)] += 1
    return counts


def _shade(count):
    return c.blend(c.SELECTED, 0.12 + 0.88 * count / 10) if count else c.EMPTY


def stability(output=None):
    """Selection counts of the synthetic features and of the MNIST pixels for 3 vs. 8."""
    counts = synthetic_counts()
    runs = load_npz("mnist38_lambda1.44_seeds0-9.npz")
    frequency = runs["selected"].sum(axis=0)
    means = load_npz("mnist38_lambda1.44.npz")

    fig = style.figure(4.35)
    ax = fig.add_axes((0.155, 0.075, 0.41, 0.70))
    position, x = {}, 0.0
    for group in GROUPS:
        for i in group:
            position[i] = x
            x += 1
        x += 0.4
    for row, task in enumerate(TASKS):
        y = len(TASKS) - 1 - row
        for i, px in position.items():
            n = counts[row, i]
            ax.add_patch(plt.Rectangle((px, y), 0.95, 0.92, lw=0.6, ec=c.GRID, fc=_shade(n)))
            ax.text(px + 0.475, y + 0.44, str(n), ha="center", va="center",
                    fontsize=ty.TITLE if n else ty.NOTE, fontweight="semibold" if n else "normal",
                    color=c.INK if n else c.INACTIVE_LINE)
        ax.text(-0.25, y + 0.44, task.title.replace(", ", ",\n"), ha="right", va="center",
                fontsize=ty.LABEL, linespacing=1.15)
    for i, px in position.items():
        ax.text(px + 0.475, len(TASKS) + 0.05, FEATURES[i], ha="center", va="bottom",
                fontsize=ty.TITLE)
    for group in GROUPS:
        left = position[group[0]]
        ax.plot([left, left + 1.95], [-0.10] * 2, color=c.INK_SECONDARY, lw=0.9)
    for first, last, label in [(0, 3, "pairs of redundant features"), (4, 4, "noise")]:
        middle = (position[GROUPS[first][0]] + position[GROUPS[last][1]] + 0.95) / 2
        ax.text(middle, -0.17, label, ha="center", va="top", fontsize=ty.NOTE,
                color=c.INK_SECONDARY)
    ax.set_xlim(0, x - 0.4)
    ax.set_ylim(-0.5, len(TASKS) + 0.32)
    ax.axis("off")

    # The part of the image that holds all selected pixels, enlarged so that counts are readable.
    rows, columns = (3, 26), (4, 24)
    side = 0.70 * fig.get_figheight() / (rows[1] - rows[0])
    ax = fig.add_axes((0.985 - side * (columns[1] - columns[0]) / ty.WIDTH, 0.075,
                       side * (columns[1] - columns[0]) / ty.WIDTH, 0.70))
    style.image(ax, np.zeros((28, 28)), c.INTENSITY_MAP, 0, 1)
    for i in np.flatnonzero(frequency):
        ax.add_patch(plt.Rectangle((i % 28 - 0.5, i // 28 - 0.5), 1, 1, lw=0.6, ec="white",
                                   fc=_shade(frequency[i]), zorder=3))
        if frequency[i] > 1:
            ax.text(i % 28, i // 28 + 0.05, str(frequency[i]), ha="center", va="center",
                    fontsize=ty.SMALL, color=c.INK, zorder=6)
    for name, color in [("mean3", c.blend(c.NEGATIVE, 0.6)), ("mean8", c.blend(c.POSITIVE, 0.55))]:
        style.outline(ax, means[name].reshape(28, 28), color, lw=1.6, zorder=2)
    ax.set_xlim(columns[0] - 0.5, columns[1] - 0.5)
    ax.set_ylim(rows[1] - 0.5, rows[0] - 0.5)
    left = ax.get_position().x0
    sizes = runs["selected"].sum(axis=1)
    fig.text(left, 0.055, f"{sizes.min()} to {sizes.max()} pixels per run, "
             f"{np.count_nonzero(frequency)} different ones", fontsize=ty.NOTE,
             color=c.INK_SECONDARY, va="top")
    ax.plot([], [], color=c.blend(c.NEGATIVE, 0.6), lw=1.6, label="mean 3")
    ax.plot([], [], color=c.blend(c.POSITIVE, 0.55), lw=1.6, label="mean 8")
    ax.legend(loc="lower right", bbox_to_anchor=(1.03, 0.995), ncol=2, handlelength=0.9,
              handletextpad=0.35, columnspacing=0.8, borderaxespad=0.2)

    style.panel_title(fig, 0.0125, 0.82, "a", "Synthetic data")
    style.panel_title(fig, left, 0.82, "b", "MNIST, 3 vs. 8")
    style.heading(fig, "Most seeds select the same synthetic features, but not the same pixels",
                  "Number of runs, of ten, that select a feature or pixel (synthetic data: seeds "
                  "15 to 24, MNIST: seeds 0 to 9). Pixels without a number: one run.")
    return save_figure(fig, "stability", output)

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


def stability(output=None):
    """Selection counts of the synthetic features and of the MNIST pixels for 3 against 8."""
    counts = synthetic_counts()
    runs = load_npz("mnist38_lambda1.44_seeds0-9.npz")
    frequency = runs["selected"].sum(axis=0)
    means = load_npz("mnist38_lambda1.44.npz")

    fig = style.figure(4.15)
    ax = fig.add_axes((0.185, 0.10, 0.445, 0.625))
    position, x = {}, 0.0
    for group in GROUPS:
        for i in group:
            position[i] = x
            x += 1
        x += 0.45
    for row in range(len(TASKS)):
        for i, px in position.items():
            n = counts[row, i]
            ax.add_patch(plt.Rectangle((px, len(TASKS) - 1 - row), 0.94, 0.9, lw=0,
                                       facecolor=c.blend(c.SELECTED, n / 10, "#F1F5F9")))
            ax.text(px + 0.47, len(TASKS) - 1 - row + 0.43, str(n), ha="center", va="center",
                    fontsize=ty.LABEL, color=c.INK if n else c.INACTIVE_LINE)
    for i, px in position.items():
        ax.text(px + 0.47, len(TASKS) + 0.04, FEATURES[i], ha="center", va="bottom",
                fontsize=ty.LABEL)
    for k, group in enumerate(GROUPS):
        left = position[group[0]]
        ax.plot([left, left + 1.94], [-0.14] * 2, color=c.INK_SECONDARY, lw=0.8)
        ax.text(left + 0.97, -0.24, "pair" if k < 4 else "noise", ha="center", va="top",
                fontsize=ty.NOTE, color=c.INK_SECONDARY)
    for row, task in enumerate(TASKS):
        ax.text(-0.25, len(TASKS) - 1 - row + 0.43, task.title.replace(", ", ",\n"), ha="right",
                va="center", fontsize=ty.LABEL, linespacing=1.15)
    ax.set_xlim(0, x - 0.45)
    ax.set_ylim(-0.6, len(TASKS) + 0.4)
    ax.axis("off")
    fig.text(0.0125, 0.79, "a", fontsize=ty.TITLE, fontweight="semibold")
    fig.text(0.0325, 0.79, "Synthetic data: runs that select a feature (of 10)",
             fontsize=ty.TITLE - 0.8)

    side = 2.6
    ax = fig.add_axes((0.675, 0.10, side / ty.WIDTH, side / fig.get_figheight()))
    outline = (means["mean3"] + means["mean8"]).reshape(28, 28) / 2
    style.image(ax, outline, c.INTENSITY_MAP, 0, 3.2)
    for i in np.flatnonzero(frequency):
        ax.add_patch(plt.Rectangle((i % 28 - 0.5, i // 28 - 0.5), 1, 1, lw=0.4, ec="white",
                                   facecolor=c.blend(c.SELECTED, 0.18 + 0.82 * frequency[i] / 10,
                                                     "#FFFFFF")))
        if frequency[i] >= 5:
            ax.text(i % 28, i // 28 + 0.06, str(frequency[i]), ha="center", va="center",
                    fontsize=4.6, color=c.INK)
    sizes = runs["selected"].sum(axis=1)
    fig.text(0.675, 0.79, "b", fontsize=ty.TITLE, fontweight="semibold")
    fig.text(0.695, 0.79, "MNIST, 3 against 8: pixels", fontsize=ty.TITLE - 0.8)
    fig.text(0.675, 0.045, f"{sizes.min()} to {sizes.max()} pixels per run, "
             f"{np.count_nonzero(frequency)} different ones", fontsize=ty.NOTE,
             color=c.INK_SECONDARY)
    style.heading(fig, "Which features are selected again with another seed",
                  "Ten runs per task (synthetic data: seeds 15 to 24, MNIST: seeds 0 to 9). "
                  "Darker amber: selected in more runs.")
    return save_figure(fig, "stability", output)

"""Selected pixels on MNIST, with ten digits and with the digits 3 and 8 only."""

import numpy as np

from .. import colors as c
from .. import style
from .. import typography as ty
from ..data import EXAMPLE, load_json, load_npz, percent, scores
from ..export import save_figure


def _thumbnail(fig, x, y, side):
    """Axes of ``side`` inches with the lower left corner at (x, y) inches."""
    height = fig.get_figheight()
    return fig.add_axes((x / ty.WIDTH, y / height, side / ty.WIDTH, side / height))


def _mask_of(selected):
    kept = np.zeros(784)
    kept[selected] = 1
    return kept.reshape(28, 28)


def mnist_selected(output=None):
    """The 67 selected pixels on the mean image and on one example of every digit."""
    run = load_npz("mnist_lambda10.npz")
    summary = load_json("mnist_lambda10_summary.json")
    selected = np.array(summary["selected"])
    examples = load_npz("mnist_examples.npz")["images"][:, EXAMPLE] / 255
    kept = _mask_of(selected)

    fig = style.figure(5.1)
    height = fig.get_figheight()
    margin, side, top = 0.11, 2.72, 4.25
    ax = _thumbnail(fig, margin, top - side, side)
    style.image(ax, run["mean_image"].reshape(28, 28) / 255, c.INTENSITY_MAP, 0, 1.3)
    style.mark_pixels(ax, selected, lw=0.6)

    ax = fig.add_axes((0.50 / ty.WIDTH, 0.46 / height, (margin + side - 0.50) / ty.WIDTH,
                       0.55 / height))
    epochs = np.arange(1, len(run["num"]) + 1)
    ax.plot(epochs, run["num"], color=c.SELECTION)
    ax.plot(epochs[-1], run["num"][-1], "o", ms=6, color=c.SELECTED, mec=c.INK, mew=0.7,
            clip_on=False, zorder=5)
    ax.set_yscale("log")
    ax.set_ylim(55, 950)
    ax.set_yticks([67, 784], ["67", "784"])
    ax.minorticks_off()
    ax.set_xlim(1, 300)
    ax.set_xticks([1, 100, 200, 300])
    ax.set_xlabel("epoch", labelpad=0)

    small, gap = 0.99, 0.085
    left = ty.WIDTH - margin - 5 * small - 4 * gap
    for digit in range(10):
        x = left + (digit % 5) * (small + gap)
        y = top - small - (digit // 5) * (2 * small + 0.16)
        style.image(_thumbnail(fig, x, y, small), examples[digit], c.INTENSITY_MAP, 0, 1)
        style.image(_thumbnail(fig, x, y - small, small), c.masked(examples[digit], kept))
    titles = [(margin, top + 0.12, "a", "Selected pixels on the mean image"),
              (left, top + 0.12, "b", "Test images, and the same seen through the 67 pixels"),
              (margin, 1.14, "c", "Pixels above $\\delta$ (log scale)")]
    for x, y, letter, title in titles:
        style.panel_title(fig, x / ty.WIDTH, y / height, letter, title)
    before, after = scores(summary, "accuracy")["task network"]
    style.heading(fig, f"MNIST, ten digits: {percent(after)} accuracy with {len(selected)} of 784 "
                  "pixels",
                  f"Task network retrained on the selected pixels; with all pixels it reaches "
                  f"{percent(before)} (one run, $\\lambda$ = 10, seed 0). In b, gray pixels are "
                  "removed.")
    return save_figure(fig, "mnist_selected", output)


def mnist38_selected(output=None):
    """Mean digits, the 18 pixels on their difference, and what they measure."""
    run = load_npz("mnist38_lambda1.44.npz")
    summary = load_json("mnist38_lambda1.44_summary.json")
    selected = np.array(summary["selected"])
    three, eight = run["mean3"], run["mean8"]
    difference = eight - three
    limit = np.abs(difference).max()
    # Pixels are numbered by the difference of the two digits, from more ink in 8 to more in 3.
    order = selected[np.argsort(-difference[selected])]

    fig = style.figure(6.35)
    height = fig.get_figheight()
    margin, top, large = 0.11, 5.42, 3.3
    small = (large - 0.42) / 2
    for y, values, letter, title in [(top, three, "a", "Mean 3"),
                                     (top - small - 0.42, eight, "b", "Mean 8")]:
        ax = _thumbnail(fig, margin, y - small, small)
        style.image(ax, values.reshape(28, 28), c.INTENSITY_MAP, 0, 0.9)
        style.panel_title(fig, margin / ty.WIDTH, (y + 0.1) / height, letter, title)

    # The middle of the image, where all pixels lie, so that the numbers are readable.
    first, last = 3, 25
    x_map = margin + small + 0.38
    ax = _thumbnail(fig, x_map, top - large, large)
    style.image(ax, difference.reshape(28, 28), c.SIGNED_MAP, -limit, limit)
    style.mark_pixels(ax, selected, lw=0.8)
    for number, i in enumerate(order, 1):
        ax.text(i % 28, i // 28 + 0.05, str(number), ha="center", va="center",
                fontsize=ty.SMALL, zorder=6)
    ax.set_xlim(first - 0.5, last - 0.5)
    ax.set_ylim(last - 0.5, first - 0.5)
    style.panel_title(fig, x_map / ty.WIDTH, (top + 0.1) / height, "c",
                      "Selected pixels on mean 8 minus mean 3")

    # Accuracy
    x_acc = x_map + large + 0.36
    ax = fig.add_axes((x_acc / ty.WIDTH, (top - 2.05) / height,
                       (ty.WIDTH - 0.17 - x_acc) / ty.WIDTH, 1.93 / height))
    for k, (model, (before, after)) in enumerate(scores(summary, "accuracy").items()):
        y, marker = 1 - k, "os"[k]
        ax.plot([100 * after, 100 * before], [y] * 2, color=c.INACTIVE, lw=2.2, zorder=2)
        ax.plot(100 * before, y, marker, ms=8, mfc="white", mec=c.INK_SECONDARY, mew=1.5)
        ax.plot(100 * after, y, marker, ms=8, mfc=c.SELECTED, mec=c.INK, mew=0.8)
        ax.text(96.6, y + 0.36, model, fontsize=ty.LABEL, va="center", fontweight="semibold")
        for value, note in [(before, "784 pixels"), (after, "18 pixels")]:
            ax.annotate(f"{percent(value)[:-2]}", (100 * value, y), xytext=(0, -8),
                        textcoords="offset points", ha="center", va="top", fontsize=ty.LABEL,
                        fontweight="semibold")
            if k == 0:
                ax.annotate(note, (100 * value, y), xytext=(0, -20), ha="center", va="top",
                            textcoords="offset points", fontsize=ty.NOTE, color=c.INK_SECONDARY)
    ax.set_yticks([])
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlim(96.6, 100)
    ax.set_xticks([97, 98, 99, 100])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.set_xlabel("validation accuracy (%)")
    style.panel_title(fig, x_acc / ty.WIDTH, (top + 0.1) / height, "d", "Retrained models")

    key_y = (top - large + 0.03) / height
    for k, (color, label) in enumerate([(c.POSITIVE, "more ink in an 8"),
                                        (c.NEGATIVE, "more ink in a 3")]):
        y = key_y + (0.24 - 0.22 * k) / height
        fig.add_artist(style.patch((x_acc / ty.WIDTH, y), 0.13 / ty.WIDTH, 0.13 / height, color))
        fig.text((x_acc + 0.2) / ty.WIDTH, y + 0.065 / height, label, fontsize=ty.NOTE,
                 color=c.INK_SECONDARY, va="center")
    fig.text((x_acc) / ty.WIDTH, key_y + 0.55 / height, "Background of c", fontsize=ty.NOTE,
             va="center")

    # Mean intensity of the two digits at every selected pixel.
    ax = fig.add_axes((0.068, 0.45 / height, 0.917, 1.12 / height))
    x = np.arange(1, len(order) + 1)
    ax.vlines(x, three[order], eight[order], color=c.INACTIVE, lw=2.2, zorder=2)
    ax.plot(x, three[order], "o", ms=7, color=c.NEGATIVE, mec="white", mew=0.8, zorder=3)
    ax.plot(x, eight[order], "D", ms=6, color=c.POSITIVE, mec="white", mew=0.8, zorder=4)
    ax.set_xlim(0.4, len(order) + 0.6)
    ax.set_xticks(x)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 0.88)
    ax.set_yticks([0, 0.4, 0.8])
    ax.grid(axis="y")
    ax.set_ylabel("mean ink")
    ax.set_xlabel("pixel, numbered as in c", labelpad=1)
    handles = [ax.plot([], [], "D", ms=6, color=c.POSITIVE, mec="white")[0],
               ax.plot([], [], "o", ms=7, color=c.NEGATIVE, mec="white")[0]]
    ax.legend(handles, ["mean 8", "mean 3"], loc="lower right", ncol=2, handletextpad=0.2,
              columnspacing=1.0, borderaxespad=0, bbox_to_anchor=(1, 1.03))
    style.panel_title(fig, margin / ty.WIDTH, 1.69 / height, "e",
                      "What the 18 pixels measure")
    style.heading(fig, f"MNIST, 3 vs. 8: {percent(summary_score(summary))} accuracy with "
                  f"{len(selected)} of 784 pixels",
                  f"Binary task, one run ($\\lambda$ = 1.44, seed 0). "
                  f"{np.sum(difference[selected] > 0)} of the 18 pixels carry more ink in an 8, "
                  "mostly where it closes its loops on the left.")
    return save_figure(fig, "mnist38_selected", output)


def summary_score(summary):
    """Accuracy of the task network retrained on the selected features."""
    return scores(summary, "accuracy")["task network"][1]

"""Selected pixels on MNIST, with ten digits and with the digits 3 and 8 only."""

import matplotlib.pyplot as plt
import numpy as np

from .. import colors as c
from .. import style
from .. import typography as ty
from ..data import load_json, load_npz, percent, scores
from ..export import save_figure


def _thumbnail(fig, x, y, side):
    """Axes of ``side`` inches with the lower left corner at (x, y) inches."""
    height = fig.get_figheight()
    return fig.add_axes((x / ty.WIDTH, y / height, side / ty.WIDTH, side / height))


def _masked_image(ax, image, kept):
    """Show an image at the kept pixels only; the removed pixels stay gray."""
    style.image(ax, np.ones((28, 28)), c.INTENSITY_MAP, 0, 18)
    big = np.kron(np.where(kept, image, 0), np.ones((16, 16)))
    alpha = np.kron(kept, np.ones((16, 16)))
    ax.imshow(big, cmap=c.INTENSITY_MAP, vmin=0, vmax=1, alpha=alpha, interpolation="nearest",
              extent=(-0.5, 27.5, 27.5, -0.5))


def mnist_selected(output=None):
    """The 67 selected pixels on the mean image and on one example of every digit."""
    run = load_npz("mnist_lambda10.npz")
    summary = load_json("mnist_lambda10_summary.json")
    selected = np.array(summary["selected"])
    examples = load_npz("mnist_examples.npz")["images"][:, 0] / 255
    kept = np.zeros(784, bool)
    kept[selected] = True
    kept = kept.reshape(28, 28)

    fig = style.figure(5.3)
    height = fig.get_figheight()
    margin, side, label_y = 0.11, 2.75, 4.52 / height
    ax = _thumbnail(fig, margin, 4.42 - side, side)
    style.image(ax, run["mean_image"].reshape(28, 28) / 255, c.INTENSITY_MAP, 0, 1.1)
    style.mark_pixels(ax, selected, lw=0.6)

    ax = fig.add_axes((0.62 / ty.WIDTH, 0.47 / height, (side - 0.51) / ty.WIDTH, 0.80 / height))
    epochs = np.arange(1, len(run["num"]) + 1)
    ax.plot(epochs, run["num"], color=c.SELECTION)
    ax.plot(epochs[-1], run["num"][-1], "o", ms=6, color=c.SELECTED, mec=c.INK, mew=0.7,
            clip_on=False, zorder=5)
    ax.set_yscale("log")
    ax.set_yticks([67, 200, 784], ["67", "200", "784"])
    ax.minorticks_off()
    ax.set_xlim(1, 300)
    ax.set_xticks([1, 100, 200, 300])
    ax.grid(axis="y")
    ax.set_xlabel("epoch", labelpad=1)
    ax.set_title("pixels above $\\delta$", fontsize=ty.NOTE, fontweight="normal", loc="right", pad=-4)

    small, gap = 0.99, 0.085
    left = ty.WIDTH - margin - 5 * small - 4 * gap
    for digit in range(10):
        x = left + (digit % 5) * (small + gap)
        y = 4.42 - small - (digit // 5) * (2 * small + 0.21)
        style.image(_thumbnail(fig, x, y, small), examples[digit], c.INTENSITY_MAP, 0, 1)
        _masked_image(_thumbnail(fig, x, y - small - 0.04, small), examples[digit], kept)
    for x, letter, title in [
            (margin, "a", f"{len(selected)} of 784 pixels, on the mean image"),
            (left, "b", "Test images, and what the selected pixels show of them")]:
        fig.text(x / ty.WIDTH, label_y, letter, fontsize=ty.TITLE, fontweight="semibold")
        fig.text((x + 0.18) / ty.WIDTH, label_y, title, fontsize=ty.TITLE - 0.8)
    task, _ = scores(summary, "accuracy").values()
    style.heading(fig, "MNIST with ten digits: 67 of 784 pixels are kept",
                  f"Validation accuracy of the retrained task network: {percent(task[0])} with "
                  f"all pixels, {percent(task[1])} with the selected ones "
                  f"(one run, $\\lambda$ = 10, seed 0).")
    return save_figure(fig, "mnist_selected", output)


def mnist38_selected(output=None):
    """Mean digits, their difference, the 18 pixels, and what they measure."""
    run = load_npz("mnist38_lambda1.44.npz")
    summary = load_json("mnist38_lambda1.44_summary.json")
    selected = np.array(summary["selected"])
    three, eight = run["mean3"], run["mean8"]
    difference = eight - three
    limit = np.abs(difference).max()

    fig = style.figure(6.25)
    height = fig.get_figheight()
    side, gap = 2.0, (0.975 * ty.WIDTH - 8.0) / 3
    row = 3.18
    axes = [fig.add_axes(((0.0125 * ty.WIDTH + k * (side + gap)) / ty.WIDTH, row / height,
                          side / ty.WIDTH, side / height)) for k in range(4)]
    style.image(axes[0], three.reshape(28, 28), c.INTENSITY_MAP, 0, 0.9)
    style.image(axes[1], eight.reshape(28, 28), c.INTENSITY_MAP, 0, 0.9)
    for ax in axes[2:]:
        style.image(ax, difference.reshape(28, 28), c.SIGNED_MAP, -limit, limit)
    style.mark_pixels(axes[3], selected, lw=0.7)
    for ax, letter, title in zip(axes, "abcd", ["Mean 3", "Mean 8", "Mean 8 minus mean 3",
                                                "18 selected pixels"]):
        style.panel_label(ax, letter, title)
    key = row / height - 0.028
    for x, color, label in [(axes[2].get_position().x0, c.NEGATIVE, "more ink in 3"),
                            (axes[2].get_position().x0 + 0.118, c.POSITIVE, "more ink in 8")]:
        fig.patches.append(plt.Rectangle(
            (x, key - 0.008), 0.011, 0.0155, transform=fig.transFigure, facecolor=color))
        fig.text(x + 0.016, key, label, fontsize=ty.NOTE, color=c.INK_SECONDARY, va="center")

    # Mean intensity of the two digits at every selected pixel.
    ax = fig.add_axes((0.068, 0.105, 0.545, 0.275))
    order = selected[np.argsort(-difference[selected])]
    x = np.arange(len(order))
    ax.vlines(x, three[order], eight[order], color=c.INACTIVE, lw=2.2, zorder=2)
    ax.plot(x, three[order], "o", ms=6.5, color=c.NEGATIVE, mec="white", mew=0.8, zorder=3)
    ax.plot(x, eight[order], "D", ms=5.6, color=c.POSITIVE, mec="white", mew=0.8, zorder=4)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_xticks(x, [f"{i // 28}\n{i % 28}" for i in order], fontsize=ty.SMALL)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.annotate("row\ncol.", (0, 0), xycoords="axes fraction", xytext=(-5, -4.6),
                textcoords="offset points", ha="right", va="top", fontsize=ty.SMALL,
                color=c.INK_SECONDARY)
    ax.set_ylim(0, 0.85)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.grid(axis="y")
    ax.set_ylabel("mean intensity")
    handles = [ax.plot([], [], "o", ms=6.5, color=c.NEGATIVE, mec="white")[0],
               ax.plot([], [], "D", ms=5.6, color=c.POSITIVE, mec="white")[0]]
    ax.legend(handles, ["digit 3", "digit 8"], loc="upper right", ncol=2, handletextpad=0.2,
              columnspacing=1.0, borderaxespad=0, bbox_to_anchor=(1, 1.17))
    style.panel_label(ax, "e", "Mean ink at the 18 pixels", x=-0.1015)

    ax = fig.add_axes((0.735, 0.105, 0.25, 0.275))
    for k, (model, (before, after)) in enumerate(scores(summary, "accuracy").items()):
        marker = "os"[k]
        ax.plot([100 * after, 100 * before], [1 - k] * 2, color=c.INACTIVE, lw=2.2, zorder=2)
        ax.plot(100 * before, 1 - k, marker, ms=8, mfc="white", mec=c.INK_SECONDARY, mew=1.5)
        ax.plot(100 * after, 1 - k, marker, ms=8, mfc=c.SELECTED, mec=c.INK, mew=0.8)
        for value, note in [(before, "784 pixels"), (after, "18 pixels")]:
            ax.annotate(f"{percent(value)[:-2]}", (100 * value, 1 - k), xytext=(0, 7),
                        textcoords="offset points", ha="center", va="bottom", fontsize=ty.LABEL,
                        fontweight="semibold")
            if k == 0:
                ax.annotate(note, (100 * value, 1 - k), xytext=(0, 20), ha="center",
                            textcoords="offset points", fontsize=ty.NOTE, color=c.INK_SECONDARY)
    ax.set_yticks([1, 0], ["task\nnetwork", "SVM"])
    ax.tick_params(axis="y", length=0, labelcolor=c.INK)
    ax.set_ylim(-0.55, 1.75)
    ax.set_xlim(96, 100)
    ax.set_xticks([96, 97, 98, 99, 100])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.set_xlabel("validation accuracy (%)")
    style.panel_label(ax, "f", "Retrained models", x=-0.27)
    style.heading(fig, "MNIST, only the digits 3 and 8: 18 of 784 pixels are kept",
                  f"Binary task, one run ($\\lambda$ = 1.44, seed 0). {np.sum(difference[selected] > 0)} of "
                  "the 18 pixels carry more ink in an 8, mostly where it closes its loops on the left.")
    return save_figure(fig, "mnist38_selected", output)

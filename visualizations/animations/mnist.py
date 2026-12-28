"""The mask on MNIST during training, with ten digits and with the digits 3 and 8."""

import numpy as np

from .. import colors as c
from .. import style
from .. import typography as ty
from ..data import EXAMPLE, load_json, load_npz, percent, scores
from ..drawing import ramp
from .synthetic import epoch_at

TRAINING, HOLD = 9.0, 4.0
THRESHOLD = 0.01


class MnistScene:
    """Mask on the left, masked test images in the middle, curves on the right."""

    duration = TRAINING + HOLD
    size = (ty.WIDTH, 4.35)
    run_file, summary_file = "mnist_lambda10.npz", "mnist_lambda10_summary.json"
    digits = [(d, EXAMPLE) for d in range(10)]  # digit, example
    columns = 2
    title = "MNIST, ten digits"
    accuracy_range = (0.90, 0.96)
    count_ticks = [67, 200, 784]

    def __init__(self):
        run = load_npz(self.run_file)
        self.run = run
        self.masks = run["masks"].T.reshape(-1, 28, 28)
        self.count = run["num"].astype(int)
        self.accuracy = run["val_metric"]
        self.epochs = len(self.count)
        images = load_npz("mnist_examples.npz")["images"] / 255
        self.examples = [images[d, k] for d, k in self.digits]
        summary = load_json(self.summary_file)
        self.selected = np.array(summary["selected"])
        self.retrained = scores(summary, "accuracy")["task network"]

    def mask_panel(self, ax, mask, final):
        """The mask itself on a teal scale; the selected pixels turn amber at the end."""
        style.image(ax, mask, c.MASK_MAP, 0, 1)
        if final > 0:
            style.mark_pixels(ax, self.selected, lw=0.6, alpha=final)

    def mask_title(self):
        return "Mask value of every pixel"

    def draw(self, time):
        """Return the figure at ``time`` seconds."""
        epoch = epoch_at(time, self.epochs, TRAINING, 2.6)
        final = ramp(time, TRAINING, TRAINING + 0.6)
        mask = self.masks[epoch - 1]
        width, height = self.size
        fig = style.figure(height)

        def box(x, y, w, h):
            return fig.add_axes((x / width, y / height, w / width, h / height))

        side, bottom = 3.0, 0.68
        ax = box(0.11, bottom, side, side)
        self.mask_panel(ax, mask, final)
        style.panel_label(ax, "a", self.mask_title(), dy=6)

        rows, gap, x_thumbs = len(self.examples) // self.columns, 0.05, 3.36
        thumb = (side - (rows - 1) * gap) / rows
        for k, example in enumerate(self.examples):
            ax = box(x_thumbs + (k % self.columns) * (thumb + gap),
                     bottom + side - thumb - (k // self.columns) * (thumb + gap), thumb, thumb)
            style.image(ax, c.masked(example, mask))
            if k == 0:
                style.panel_label(ax, "b", self.input_title, dy=6)

        epochs = np.arange(1, self.epochs + 1)
        left = x_thumbs + self.columns * (thumb + gap) + 0.62
        w, h = ty.WIDTH - 0.21 - left, 1.08
        for y, values, color, label, letter in [
                (bottom + side - h, self.count, c.SELECTION, "Pixels above $\\delta$", "c"),
                (bottom + 0.05, 100 * self.accuracy, c.TASK, "Validation accuracy (%)", "d")]:
            ax = box(left, y, w, h)
            ax.plot(epochs, values, color=color, lw=1.2, alpha=0.25)
            ax.plot(epochs[:epoch], values[:epoch], color=color, lw=1.8)
            ax.plot(epoch, values[epoch - 1], "o", ms=6.5, color=color, mec="white", mew=1,
                    clip_on=False, zorder=5)
            ax.set_xscale("log")
            ax.set_xlim(1, self.epochs)
            ax.set_xticks([1, 10, 100, 300], ["1", "10", "100", "300"])
            ax.grid(axis="y")
            style.panel_label(ax, letter, label, x=-0.36 / w, dy=6)
            value = f"{values[epoch - 1]:.0f}" if letter == "c" else f"{values[epoch - 1]:.1f}"
            ax.annotate(value, (1, 1), xycoords="axes fraction", xytext=(0, 5),
                        textcoords="offset points", ha="right", va="bottom",
                        fontsize=ty.TITLE + 3, fontweight="semibold")
            if letter == "c":
                ax.set_yscale("log")
                ax.set_ylim(self.count_ticks[0] * 0.8, 950)
                ax.set_yticks(self.count_ticks, [str(t) for t in self.count_ticks])
            else:
                low, high = self.accuracy_range
                ax.set_ylim(100 * low, 100 * high)
                ax.set_xlabel("epoch (log scale)", labelpad=1)
            ax.minorticks_off()

        style.heading(fig, self.title)
        fig.text(0.9875, 1 - 0.10 / height, f"epoch {epoch} of {self.epochs}", ha="right",
                 va="top", fontsize=ty.TITLE)
        before, after = self.retrained
        if final > 0:
            fig.text(0.0125, 0.17 / height, f"{len(self.selected)} of 784 pixels are selected. "
                     f"A task network retrained on them reaches {percent(after)} validation "
                     f"accuracy, with all pixels {percent(before)}.", fontsize=ty.LABEL,
                     alpha=final, va="center")
        else:
            fig.text(0.0125, 0.17 / height, self.caption, fontsize=ty.NOTE, va="center",
                     color=c.INK_SECONDARY)
        return fig

    input_title = "Masked inputs"
    caption = (r"One run, $\lambda$ = 10, seed 0. a: mean over an epoch. b: test images, removed "
               "pixels gray. d: task network during the joint training.")


class MnistPairScene(MnistScene):
    """The same for the binary task 3 vs. 8, with the outlines of the two mean digits."""

    run_file, summary_file = "mnist38_lambda1.44.npz", "mnist38_lambda1.44_summary.json"
    digits = [(3, 1), (8, 1), (3, 2), (8, 2), (3, 3), (8, 3)]
    title = "MNIST, 3 vs. 8"
    accuracy_range = (0.96, 1.0)
    count_ticks = [18, 50, 200, 784]
    input_title = "Inputs of the task network"
    caption = (r"One run, $\lambda$ = 1.44, seed 0. a: mean over an epoch. b: test images, removed "
               "pixels gray. d: task network during the joint training.")

    def mask_title(self):
        return "Mask value of every pixel"

    def mask_panel(self, ax, mask, final):
        """The mask in teal under the outlines of the two mean digits."""
        super().mask_panel(ax, mask, final)
        for name, color, label, x in [("mean3", c.NEGATIVE, "mean 3", 0.03),
                                      ("mean8", c.POSITIVE, "mean 8", 0.24)]:
            style.outline(ax, self.run[name].reshape(28, 28), color, lw=1.5)
            ax.plot([x, x + 0.045], [0.04] * 2, color=color, lw=1.8, transform=ax.transAxes)
            ax.text(x + 0.06, 0.04, label, transform=ax.transAxes, va="center",
                    fontsize=ty.NOTE, color=c.INK_SECONDARY)

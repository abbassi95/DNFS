"""What the shuffled input does to the mask, from the recorded run of the method animation."""

import numpy as np

from .. import colors as c
from .. import style
from .. import typography as ty
from ..data import load_npz
from ..drawing import cells
from ..export import save_figure

EPOCHS = [1, 10, 50, 400]


def shuffling(output=None):
    """Pairing of rows, sample-level masks at four epochs, and the spread between rows."""
    run = load_npz("method_step_seed15.npz")
    masks, order = run["step_mask"], run["permutation"][:6]
    fig = style.figure(4.7)

    ax = fig.add_axes((0.0, 0.0, 0.27, 0.83))
    height = 4.7 * 0.83
    ax.set_xlim(0, 0.27 * ty.WIDTH)
    ax.set_ylim(0, height)
    ax.axis("off")
    cell = 0.085
    x_std = ((run["x"] - run["x"].mean(0)) / run["x"].std(0))[:6]
    for k, sample in enumerate(order):
        y = height - 0.45 - k * 0.33
        cells(ax, 0.30, y, x_std[k], c.SIGNED_MAP, -2.2, 2.2, cell)
        cells(ax, 1.42, y, masks[0][k], c.MASK_MAP, 0, 1, cell)
        ax.text(0.24, y - cell / 2, str(k + 1), ha="right", va="center", fontsize=ty.NOTE,
                color=c.INK_SECONDARY)
        ax.text(2.31, y - cell / 2, str(sample + 1), ha="left", va="center", fontsize=ty.NOTE,
                color=c.INK_SECONDARY)
        ax.text(1.285, y - cell / 2, r"$\odot$", ha="center", va="center", fontsize=ty.LABEL)
    top = height - 0.27
    ax.text(0.30, top, "row of $x$", fontsize=ty.NOTE, va="center")
    ax.text(1.42, top, "row of $m$", fontsize=ty.NOTE, va="center")
    ax.text(0.11, height - 0.45 - 6 * 0.33 - 0.08,
            "Numbers: sample of each row. A mask\nrow is computed from a random sample\nof "
            "the batch, so it cannot adapt to\nthe sample it multiplies.",
            fontsize=ty.NOTE, color=c.INK_SECONDARY, va="top", linespacing=1.1)
    fig.text(0.0125, 0.835, "a", fontsize=ty.TITLE, fontweight="semibold")
    fig.text(0.0325, 0.835, "Pairs in the product", fontsize=ty.TITLE - 0.8)

    for k, epoch in enumerate(EPOCHS):
        ax = fig.add_axes((0.325 + 0.088 * k, 0.115, 0.077, 0.655))
        mesh = ax.pcolormesh(masks[epoch - 1], cmap=c.MASK_MAP, vmin=0, vmax=1,
                             edgecolors="white", linewidth=0.35)
        ax.invert_yaxis()
        ax.set_yticks([0.5, 31.5] if k == 0 else [], ["1", "32"] if k == 0 else [])
        ax.set_xticks([])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(c.GRID)
        ax.set_title(f"epoch {epoch}", fontsize=ty.NOTE, fontweight="normal", loc="center", pad=4)
        if k == 0:
            ax.set_ylabel("row of the batch", labelpad=-4)
    fig.text(0.315, 0.835, "b", fontsize=ty.TITLE, fontweight="semibold")
    fig.text(0.335, 0.835, "The complete mask $m$ of one batch", fontsize=ty.TITLE - 0.8)
    fig.text(0.495, 0.075, "features $x_0$ to $x_9$", ha="center", va="center",
             fontsize=ty.LABEL)
    bar = fig.colorbar(mesh, cax=fig.add_axes((0.43, 0.035, 0.13, 0.014)),
                       orientation="horizontal", ticks=[0, 1])
    bar.outline.set_visible(False)
    bar.ax.set_xticks([])
    fig.text(0.42, 0.042, "0", ha="right", va="center", fontsize=ty.NOTE)
    fig.text(0.57, 0.042, "1", ha="left", va="center", fontsize=ty.NOTE)

    ax = fig.add_axes((0.745, 0.115, 0.24, 0.655))
    spread = masks.std(axis=1)
    epochs = np.arange(1, len(spread) + 1)
    ax.plot(epochs, spread, color=c.INACTIVE_LINE, lw=0.6, alpha=0.7)
    ax.plot(epochs, spread.mean(axis=1), color=c.SELECTION, lw=2)
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 100, 400], ["1", "10", "100", "400"])
    ax.minorticks_off()
    ax.set_xlim(1, 400)
    ax.set_ylim(0, 0.42)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.grid(axis="y")
    ax.set_xlabel("epoch (log scale)")
    ax.set_ylabel("standard deviation over the rows")
    fig.text(0.685, 0.835, "c", fontsize=ty.TITLE, fontweight="semibold")
    fig.text(0.705, 0.835, "Difference between rows", fontsize=ty.TITLE - 0.8)
    ax.text(395, 0.405, "gray: one line per feature\nteal: mean", ha="right", va="top",
            fontsize=ty.NOTE, color=c.INK_SECONDARY, linespacing=1.3)
    style.heading(fig, "The rows of the mask become equal during training",
                  "Linear synthetic classification, seed 15. The same batch of 32 samples is "
                  "passed through the networks after every epoch, with dropout as in training.")
    return save_figure(fig, "shuffling", output)

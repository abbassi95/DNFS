"""What the shuffled input does to the mask, from the recorded run of the method animation."""

import numpy as np

from .. import colors as c
from .. import style
from .. import typography as ty
from ..data import FEATURES, load_npz
from ..drawing import cells
from ..export import save_figure

EPOCHS = [1, 10, 400]


def epoch_bins(epochs, per_decade=12):
    """Groups of neighbouring epochs of about equal width on a logarithmic axis."""
    edges = np.unique(np.round(np.logspace(0, np.log10(epochs + 1),
                                           int(per_decade * np.log10(epochs + 1)))).astype(int))
    return [np.arange(a, b) for a, b in zip(edges[:-1], edges[1:])]


def shuffling(output=None):
    """Pairing of rows, sample-level masks at three epochs, and the spread between rows."""
    run = load_npz("method_step_seed15.npz")
    masks, order, selected = run["step_mask"], run["permutation"][:6], run["selected"]
    fig = style.figure(4.55)
    height = fig.get_figheight()
    top, low = 0.735, 0.15

    # a: rows of the batch next to the mask rows that multiply them
    ax = fig.add_axes((0, 0, 0.335, 1))
    ax.set_xlim(0, 0.335 * ty.WIDTH)
    ax.set_ylim(0, height)
    ax.axis("off")
    cell, x_left, m_left = 0.105, 0.33, 1.585
    pitch = (top - low) * height / 6
    x_std = ((run["x"] - run["x"].mean(0)) / run["x"].std(0))[:6]
    for k, sample in enumerate(order):
        y = top * height - 0.17 - k * pitch
        cells(ax, x_left, y, x_std[k], c.SIGNED_MAP, -2.2, 2.2, cell)
        cells(ax, m_left, y, masks[0][k], c.MASK_MAP, 0, 1, cell)
        middle = y - cell / 2
        ax.text(x_left - 0.07, middle, str(k + 1), ha="right", va="center", fontsize=ty.LABEL)
        ax.text(m_left + 10 * cell + 0.07, middle, str(sample + 1), ha="left", va="center",
                fontsize=ty.LABEL, color=c.SELECTION_TEXT, fontweight="semibold")
        ax.text((x_left + 10 * cell + m_left) / 2, middle, r"$\odot$", ha="center", va="center",
                fontsize=ty.TITLE)
    ax.text(x_left, top * height, "row of $x$", fontsize=ty.NOTE, va="center")
    ax.text(m_left, top * height, "row of $m$", fontsize=ty.NOTE, va="center")
    ax.text(x_left - 0.13, low * height - 0.02, "left: sample of this row", fontsize=ty.NOTE,
            color=c.INK_SECONDARY, va="top")
    ax.text(m_left, low * height - 0.02, "right: sample behind\nthe mask row", fontsize=ty.NOTE,
            color=c.SELECTION_TEXT, va="top", linespacing=1.15)

    # b: the mask of the whole batch
    width, gap = 0.092, 0.0135
    for k, epoch in enumerate(EPOCHS):
        ax = fig.add_axes((0.385 + (width + gap) * k, low, width, top - low))
        mesh = ax.pcolormesh(masks[epoch - 1], cmap=c.MASK_MAP, vmin=0, vmax=1,
                             edgecolors="white", linewidth=0.35)
        ax.set_ylim(32, 0)
        ax.set_yticks([0.5, 31.5] if k == 0 else [], ["1", "32"] if k == 0 else [])
        ax.set_xticks([])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(c.GRID)
        ax.set_title(f"epoch {epoch}", fontsize=ty.NOTE, fontweight="normal", loc="center", pad=4)
        if k == 0:
            ax.set_ylabel("row of the batch", labelpad=-5)
    for i in selected:  # below the last mask
        ax.plot([i + 0.12, i + 0.88], [32.6] * 2, color=c.SELECTED, lw=3, clip_on=False,
                solid_capstyle="butt")
    names = ", ".join(FEATURES[i] for i in selected)
    ax.annotate(names, (1, 0), xycoords="axes fraction", xytext=(0, -9), ha="right", va="top",
                textcoords="offset points", fontsize=ty.LABEL)
    bar_x = 0.385 + 0.014
    bar = fig.colorbar(mesh, cax=fig.add_axes((bar_x, low - 0.062, 0.12, 0.018)),
                       orientation="horizontal", ticks=[])
    bar.outline.set_edgecolor(c.INACTIVE)
    bar.outline.set_linewidth(0.6)
    y = low - 0.054
    fig.text(bar_x - 0.006, y, "0", ha="right", va="center", fontsize=ty.NOTE)
    fig.text(bar_x + 0.126, y, "1", ha="left", va="center", fontsize=ty.NOTE)

    # c: spread between the rows, averaged over groups of epochs
    ax = fig.add_axes((0.775, low, 0.21, top - low))
    spread = masks.std(axis=1)
    groups = epoch_bins(len(spread))
    x = [np.exp(np.log(g).mean()) for g in groups]
    y = np.array([spread[g - 1].mean(axis=0) for g in groups])
    for i in range(10):
        on = i in selected
        ax.plot(x, y[:, i], color=c.SELECTED if on else c.INACTIVE_LINE, lw=1.6 if on else 0.9,
                zorder=4 if on else 3)
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 100, 400], ["1", "10", "100", "400"])
    ax.minorticks_off()
    ax.set_xlim(1, 400)
    ax.set_ylim(0, 0.32)
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax.grid(axis="y")
    ax.set_xlabel("epoch (log scale)")
    ax.set_ylabel("standard deviation over the rows")
    handles = [ax.plot([], [], color=c.SELECTED, lw=2.4)[0],
               ax.plot([], [], color=c.INACTIVE_LINE, lw=1.4)[0]]
    ax.legend(handles, ["selected", "not selected"], loc="upper right", borderaxespad=0,
              handlelength=1.1, handletextpad=0.5, labelspacing=0.25, bbox_to_anchor=(1.02, 1.03))

    head = top + 0.065
    style.panel_title(fig, 0.0125, head, "a", "Pairs in the product $m \\odot x$")
    style.panel_title(fig, 0.36, head, "b", "The mask $m$ of one batch")
    style.panel_title(fig, 0.72, head, "c", "Spread of each feature")
    style.heading(fig, "The rows of the mask become equal during training",
                  "Linear synthetic classification, seed 15. The same batch of 32 samples is "
                  "passed through the networks after every epoch, with dropout as in training.")
    return save_figure(fig, "shuffling", output)

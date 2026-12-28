"""Static architecture diagram and graphical abstract."""

import numpy as np
from matplotlib.patches import Circle, Rectangle

from .. import colors as c
from .. import typography as ty
from ..animations.method import MethodScene
from ..data import load_json, load_npz, percent, scores
from ..drawing import network, page, path, picture, text
from ..export import save_figure


def method(output=None):
    """The complete training step and the mask over all epochs, as one static figure."""
    return save_figure(MethodScene().draw(0, static=True), "method", output)


def graphical_abstract(output=None):
    """DNFS on the digits 3 and 8: the two networks on the left, the result on the right."""
    summary = load_json("mnist38_lambda1.44_summary.json")
    selected = np.array(summary["selected"])
    kept = np.zeros(784)
    kept[selected] = 1
    kept = kept.reshape(28, 28)
    images = load_npz("mnist_examples.npz")["images"][[3, 8], 0] / 255
    before, after = scores(summary, "accuracy")["task network"]

    fig, ax = page(7.3)
    text(ax, 0.4, 6.92, "DNFS: two networks learn which features a task needs", ty.TITLE + 2,
         ha="left", fontweight="semibold")
    side, gap, top, low = 1.0, 0.1, 5.75, 2.85
    pair = 2 * side + gap
    x_in, x_net, x_mask, x_masked, x_task = 0.4, 3.15, 5.65, 7.0, 9.15
    mid_top, mid_low = top - side / 2, low - side / 2

    def images_at(x, y, order, mask=None):
        for k, digit in enumerate(order):
            if mask is None:
                picture(ax, x + k * (side + gap), y, side, images[digit], c.INTENSITY_MAP)
            else:
                picture(ax, x + k * (side + gap), y, side, np.ones((28, 28)), c.INTENSITY_MAP,
                        vmax=16)
                picture(ax, x + k * (side + gap), y, side, images[digit], c.INTENSITY_MAP,
                        alpha=mask)

    images_at(x_in, top, (0, 1))
    text(ax, x_in + pair / 2, top + 0.27, "batch $x$, 784 pixels")
    images_at(x_in, low, (1, 0))
    text(ax, x_in + pair / 2, low - side - 0.27, "shuffled batch $x′$")
    path(ax, [(x_in + pair / 2, top - side - 0.1), (x_in + pair / 2, low + 0.1)])

    path(ax, [(x_in + pair + 0.1, mid_low), (x_net - 0.08, mid_low)], c.SELECTION)
    network(ax, x_net, mid_low + 0.75, 1.6, 1.5, [9, 6, 6, 9], c.SELECTION, c.SELECTION_LIGHT)
    text(ax, x_net + 0.8, mid_low + 0.75 + 0.27, r"selection network $\Gamma$")
    path(ax, [(x_net + 1.68, mid_low), (x_mask - 0.3 - 0.08, mid_low)], c.SELECTION)
    mask_side = 1.6
    mask_x = x_mask - 0.3
    picture(ax, mask_x, mid_low + mask_side / 2, mask_side, kept, c.MASK_MAP)
    unit = mask_side / 28
    for i in selected:
        ax.add_patch(Rectangle((mask_x + (i % 28) * unit,
                                mid_low + mask_side / 2 - (i // 28 + 1) * unit), unit, unit,
                               facecolor=c.SELECTED, edgecolor=c.INK, linewidth=0.4, zorder=6))
    center = mask_x + mask_side / 2
    text(ax, center, mid_low - mask_side / 2 - 0.27, "mean of the mask $m$")

    ax.add_patch(Circle((center, mid_top), 0.2, facecolor="white", edgecolor=c.INK_SECONDARY,
                        linewidth=1.1, zorder=6))
    ax.add_patch(Circle((center, mid_top), 0.045, color=c.INK, zorder=7))
    path(ax, [(x_in + pair + 0.1, mid_top), (center - 0.27, mid_top)])
    path(ax, [(center, mid_low + mask_side / 2 + 0.1), (center, mid_top - 0.27)], c.SELECTION)
    path(ax, [(center + 0.27, mid_top), (x_masked - 0.08, mid_top)])
    images_at(x_masked, top, (0, 1), kept)
    text(ax, x_masked + pair / 2, top + 0.27, r"masked batch $m \odot x$")
    path(ax, [(x_masked + pair + 0.06, mid_top), (x_task + 0.3, mid_top)], c.TASK)
    network(ax, x_task + 0.38, mid_top + 0.75, 1.5, 1.5, [9, 7, 4, 2], c.TASK, c.TASK_LIGHT)
    text(ax, x_task + 1.13, mid_top + 0.75 + 0.27, r"task network $\Pi$")

    loss_x = x_task + 1.13
    path(ax, [(loss_x + 0.35, mid_top - 0.83), (loss_x + 0.35, 3.78)], c.TASK)
    path(ax, [(loss_x - 0.35, 3.78), (loss_x - 0.35, mid_top - 0.83)], c.TASK, dashed=True)
    text(ax, loss_x, 3.52, "$L_T$, task loss")
    path(ax, [(loss_x, 3.28), (loss_x, mid_low + 0.27)], c.SELECTION)
    text(ax, loss_x, mid_low, r"$L_S = \lambda L_T + p(m)$", ty.TITLE)
    path(ax, [(mask_x + mask_side + 0.1, mid_low), (loss_x - 1.08, mid_low)], c.SELECTION)
    text(ax, (mask_x + mask_side + loss_x - 1.0) / 2, mid_low + 0.2, "$p(m)$", ty.NOTE,
         c.INK_SECONDARY)
    path(ax, [(loss_x, mid_low - 0.25), (loss_x, 0.95), (x_net + 0.8, 0.95),
              (x_net + 0.8, mid_low - 0.8)], c.SELECTION, dashed=True)
    text(ax, 8.35, 0.75, "dashed: updates of the two networks after every batch", ty.NOTE,
         c.INK_SECONDARY, va="top")

    # Results
    x = 12.3
    ax.plot([x - 0.4] * 2, [0.55, 6.3], color=c.GRID, lw=0.9)
    text(ax, x, 6.02, "Digits 3 and 8 of MNIST", ty.TITLE - 0.5, ha="left",
         fontweight="semibold")
    text(ax, x, 5.3, f"{len(selected)}", 27, ha="left", fontweight="semibold")
    text(ax, x + 1.05, 5.27, "of 784 pixels kept", ha="left")
    text(ax, x, 4.35, percent(after), 19, ha="left", fontweight="semibold")
    text(ax, x, 3.94, "validation accuracy with 18 pixels", ty.NOTE, c.INK_SECONDARY, ha="left")
    text(ax, x, 3.4, percent(before), 13, c.INK_SECONDARY, ha="left", fontweight="semibold")
    text(ax, x, 3.07, "with all pixels", ty.NOTE, c.INK_SECONDARY, ha="left")
    ax.plot([x, 15.6], [2.62] * 2, color=c.GRID, lw=0.9)
    text(ax, x, 2.3, "Features kept on other data", ty.LABEL, ha="left", fontweight="semibold")
    for k, (name, file, total) in enumerate([
            ("MNIST, ten digits", "mnist_lambda10", 784),
            ("Ames housing", "ames_lambda20", 276),
            ("20 Newsgroups", "basehock_lambda2", 20000)]):
        n = load_json(f"{file}_summary.json")["n_selected"]
        y = 1.88 - 0.36 * k
        text(ax, x, y, name, ty.NOTE, c.INK_SECONDARY, ha="left")
        text(ax, 15.6, y, f"{n} of {total:,}", ty.NOTE, ha="right")
    text(ax, x, 0.68, "Single runs, code of this repository", ty.SMALL,
         c.INK_SECONDARY, ha="left")
    return save_figure(fig, "graphical_abstract", output)

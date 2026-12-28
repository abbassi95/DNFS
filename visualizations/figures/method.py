"""Static architecture diagram and graphical abstract."""

import numpy as np
from matplotlib.patches import Circle

from .. import colors as c
from .. import style
from .. import typography as ty
from ..animations.method import MethodScene
from ..data import EXAMPLE, load_json, load_npz, percent, scores
from ..drawing import UNITS, network, page, path, picture, text
from ..export import save_figure


def method(output=None):
    """The complete training step and the mask over all epochs, as one static figure."""
    return save_figure(MethodScene().draw(0, static=True), "method", output)


def graphical_abstract(output=None):
    """DNFS on the digits 3 and 8: the two networks on the left, the result on the right."""
    run = load_npz("mnist38_lambda1.44.npz")
    summary = load_json("mnist38_lambda1.44_summary.json")
    selected = np.array(summary["selected"])
    mask = run["masks"][:, -1].reshape(28, 28)  # mean of the last epoch
    images = load_npz("mnist_examples.npz")["images"][[3, 8], EXAMPLE] / 255
    before, after = scores(summary, "accuracy")["task network"]

    fig, ax = page(7.3)
    text(ax, 0.4, 6.85, "DNFS: a selection network learns which features a task network needs",
         ty.TITLE + 1.5, ha="left", fontweight="semibold")
    side, gap, top, low = 1.12, 0.1, 5.75, 2.95
    pair = 2 * side + gap
    x_in, x_net, mask_x, x_masked, x_task = 0.4, 3.2, 5.3, 6.95, 9.65
    mid_top, mid_low = top - side / 2, low - side / 2

    def images_at(x, y, order, seen=None):
        for k, digit in enumerate(order):
            values = c.masked(images[digit], np.ones((28, 28)) if seen is None else seen)
            picture(ax, x + k * (side + gap), y, side, values)

    images_at(x_in, top, (0, 1))
    text(ax, x_in + pair / 2, top + 0.27, "batch $x$, 784 pixels")
    images_at(x_in, low, (1, 0))
    text(ax, x_in + pair / 2, low - side - 0.27, "shuffled batch $x′$")
    path(ax, [(x_in + pair / 2, top - side - 0.1), (x_in + pair / 2, low + 0.1)])

    path(ax, [(x_in + pair + 0.1, mid_low), (x_net - 0.08, mid_low)], c.SELECTION)
    network(ax, x_net, mid_low + 0.75, 1.5, 1.5, [9, 6, 6, 9], c.SELECTION, c.SELECTION_LIGHT)
    text(ax, x_net + 0.75, mid_low + 0.75 + 0.27, r"selection network $\Gamma$")
    path(ax, [(x_net + 1.58, mid_low), (mask_x - 0.08, mid_low)], c.SELECTION)
    mask_side = 1.5
    picture(ax, mask_x, mid_low + mask_side / 2, mask_side, mask, c.MASK_MAP)
    center = mask_x + mask_side / 2
    text(ax, center, mid_low - mask_side / 2 - 0.27, r"mask $m = \Gamma(x′)$")

    ax.add_patch(Circle((center, mid_top), 0.2, facecolor="white", edgecolor=c.INK_SECONDARY,
                        linewidth=1.1, zorder=6))
    ax.add_patch(Circle((center, mid_top), 0.045, color=c.INK, zorder=7))
    path(ax, [(x_in + pair + 0.1, mid_top), (center - 0.27, mid_top)])
    path(ax, [(center, mid_low + mask_side / 2 + 0.1), (center, mid_top - 0.27)], c.SELECTION)
    path(ax, [(center + 0.27, mid_top), (x_masked - 0.08, mid_top)])
    images_at(x_masked, top, (0, 1), mask)
    text(ax, x_masked + pair / 2, top + 0.27, r"masked batch $m \odot x$")
    path(ax, [(x_masked + pair + 0.06, mid_top), (x_task - 0.07, mid_top)], c.TASK)
    network(ax, x_task, mid_top + 0.75, 1.5, 1.5, [9, 7, 4, 2], c.TASK, c.TASK_LIGHT)
    text(ax, x_task + 0.75, mid_top + 0.75 + 0.27, r"task network $\Pi$")

    loss_x = x_task + 0.75
    path(ax, [(loss_x + 0.35, mid_top - 0.83), (loss_x + 0.35, 3.82)], c.TASK)
    path(ax, [(loss_x - 0.35, 3.82), (loss_x - 0.35, mid_top - 0.83)], c.TASK, dashed=True)
    text(ax, loss_x, 3.56, "task loss $L_T$", ty.LABEL)
    path(ax, [(loss_x, 3.32), (loss_x, mid_low + 0.27)], c.SELECTION)
    text(ax, loss_x, mid_low, r"$L_S = \lambda L_T + p(m)$", ty.TITLE)
    path(ax, [(mask_x + mask_side + 0.1, mid_low), (loss_x - 1.12, mid_low)], c.SELECTION)
    text(ax, (mask_x + mask_side + loss_x - 1.05) / 2, mid_low + 0.2, "$p(m)$, mean of the mask",
         ty.NOTE, c.INK_SECONDARY)
    path(ax, [(loss_x, mid_low - 0.25), (loss_x, 0.95), (x_net + 0.75, 0.95),
              (x_net + 0.75, mid_low - 0.8)], c.SELECTION, dashed=True)
    text(ax, (x_net + 0.75 + loss_x) / 2, 0.73, "dashed: updates of the two networks after every batch",
         ty.NOTE, c.INK_SECONDARY, va="top")

    # Results: the selected pixels over the outlines of the two digits
    x = 11.95
    ax.plot([x - 0.3] * 2, [0.55, 6.3], color=c.GRID, lw=0.9)
    text(ax, x, 6.02, "Digits 3 and 8 of MNIST", ty.TITLE - 0.5, ha="left",
         fontweight="semibold")
    side = 1.95
    result = fig.add_axes((x / UNITS, (5.75 - side) / 7.3, side / UNITS, side / 7.3))
    style.image(result, np.zeros((28, 28)), c.INTENSITY_MAP, 0, 1)
    for name, color in [("mean3", c.blend(c.NEGATIVE, 0.6)), ("mean8", c.blend(c.POSITIVE, 0.55))]:
        style.outline(result, run[name].reshape(28, 28), color, lw=1.3)
    style.mark_pixels(result, selected, lw=0.5)
    xr = x + side + 0.2
    text(ax, xr, 5.4, f"{len(selected)}", 25, ha="left", fontweight="semibold")
    text(ax, xr, 4.88, "of 784 pixels", ty.NOTE, c.INK_SECONDARY, ha="left")
    text(ax, xr, 4.3, percent(after), 15, ha="left", fontweight="semibold")
    text(ax, xr, 3.93, "accuracy", ty.NOTE, c.INK_SECONDARY, ha="left")
    text(ax, x, 3.36, f"With all pixels: {percent(before)}. Lines: outlines\nof the mean 3 (mauve) "
         "and 8 (slate).", ty.NOTE, c.INK_SECONDARY, ha="left", va="center", linespacing=1.2)
    ax.plot([x, 15.6], [2.86] * 2, color=c.GRID, lw=0.9)
    text(ax, x, 2.55, "Features kept on other data", ty.LABEL, ha="left", fontweight="semibold")
    for k, (name, file, total) in enumerate([
            ("MNIST, ten digits", "mnist_lambda10", 784),
            ("Ames housing", "ames_lambda20", 276),
            ("20 Newsgroups", "basehock_lambda2", 20000)]):
        n = load_json(f"{file}_summary.json")["n_selected"]
        y = 2.13 - 0.36 * k
        text(ax, x, y, name, ty.NOTE, c.INK_SECONDARY, ha="left")
        text(ax, 15.6, y, f"{n} of {total:,}", ty.NOTE, ha="right")
    text(ax, x, 0.80, "Validation accuracy, single runs\nwith the code of this repository",
         ty.NOTE, c.INK_SECONDARY, ha="left", va="center", linespacing=1.2)
    return save_figure(fig, "graphical_abstract", output)

"""The two parts of the selection loss and the subset size on MNIST, 3 vs. 8."""

import numpy as np

from .. import colors as c
from .. import style
from .. import typography as ty
from ..data import load_npz
from ..export import save_figure


def _band(ax, epochs, runs, color):
    ax.fill_between(epochs, runs.min(0), runs.max(0), color=color, alpha=0.22, lw=0, zorder=3)
    ax.plot(epochs, runs.mean(0), color=color, zorder=4)


def training_dynamics(output=None):
    """Mean and range over ten seeds, on logarithmic axes."""
    runs = load_npz("mnist38_lambda1.44_seeds0-9.npz")
    weighted = float(runs["factor_loss"]) * runs["history_loss_task"]
    penalty, count = runs["history_penalization"], runs["history_num"]
    epochs = np.arange(1, penalty.shape[1] + 1)
    fig = style.figure(4.05)
    axes = fig.subplots(1, 2, gridspec_kw=dict(left=0.085, right=0.985, top=0.725, bottom=0.125,
                                               wspace=0.2))
    ax = axes[0]
    _band(ax, epochs, weighted, c.TASK)
    _band(ax, epochs, penalty, c.SELECTION)
    ax.set_ylim(8e-4, 0.4)
    ax.set_yscale("log")
    ax.set_yticks([0.001, 0.003, 0.01, 0.03, 0.1, 0.3], ["0.001", "0.003", "0.01", "0.03", "0.1", "0.3"])
    ax.set_ylabel("part of $L_S$ (log scale)")
    ax.text(290, 0.062, "penalization $p(m)$, mean of the mask", color=c.SELECTION_TEXT,
            fontsize=ty.LABEL, fontweight="semibold", va="bottom", ha="right")
    ax.text(2.2, 0.125, r"weighted task loss $\lambda L_T$", color=c.TASK, fontsize=ty.LABEL,
            fontweight="semibold", va="bottom")
    style.panel_label(ax, "a", r"Selection loss $L_S = \lambda L_T + p(m)$")

    ax = axes[1]
    _band(ax, epochs, count, c.SELECTION)
    ax.set_yscale("log")
    ax.set_ylim(12, 950)
    ax.set_yticks([20, 50, 100, 200, 784], ["20", "50", "100", "200", "784"])
    ax.set_ylabel("pixels (log scale)", labelpad=1)
    ax.annotate(f"{count[:, -1].min():.0f} to {count[:, -1].max():.0f} pixels in epoch 300",
                (300, count[:, -1].mean()), xytext=(0, 38), textcoords="offset points",
                ha="right", fontsize=ty.NOTE, color=c.INK_SECONDARY)
    style.panel_label(ax, "b", r"Pixels with a mask value above $\delta$")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlim(1, 300)
        ax.set_xticks([1, 3, 10, 30, 100, 300], ["1", "3", "10", "30", "100", "300"])
        ax.minorticks_off()
        ax.grid(axis="y")
        ax.set_xlabel("epoch (log scale)")
    style.heading(fig, "From epoch 4 on the penalization is the larger part of the selection loss",
                  "MNIST, digits 3 and 8, seeds 0 to 9. Line: mean of ten runs. Band: smallest "
                  "to largest value;\nthe lower end of the blue band leaves the axis. All values are averages over the "
                  "batches of an epoch.")
    return save_figure(fig, "training_dynamics", output)

"""Losses, penalization and subset size during training on MNIST, 3 against 8."""

import numpy as np

from .. import colors as c
from .. import style
from .. import typography as ty
from ..data import load_npz
from ..export import save_figure


def _band(ax, epochs, runs, color, label=None):
    ax.fill_between(epochs, runs.min(0), runs.max(0), color=color, alpha=0.18, lw=0)
    ax.plot(epochs, runs.mean(0), color=color, label=label)


def training_dynamics(output=None):
    """Mean and range over ten seeds; the four panels share the epoch axis."""
    runs = load_npz("mnist38_lambda1.44_seeds0-9.npz")
    factor = float(runs["factor_loss"])
    task, penalty = runs["history_loss_task"], runs["history_penalization"]
    epochs = np.arange(1, task.shape[1] + 1)
    fig = style.figure(5.4)
    axes = fig.subplots(2, 2, sharex=True, gridspec_kw=dict(
        left=0.075, right=0.985, top=0.81, bottom=0.10, hspace=0.36, wspace=0.17))

    _band(axes[0, 0], epochs, task, c.TASK)
    style.panel_label(axes[0, 0], "a", "Task loss $L_T$")
    axes[0, 0].set_ylabel("cross-entropy")
    axes[0, 0].set_ylim(0, None)

    weighted, mean_penalty = factor * task.mean(0), penalty.mean(0)
    ax = axes[0, 1]
    ax.fill_between(epochs, 0, mean_penalty, color=c.SELECTION, alpha=0.55, lw=0)
    ax.fill_between(epochs, mean_penalty, mean_penalty + weighted, color=c.TASK, alpha=0.45, lw=0)
    ax.plot(epochs, mean_penalty + weighted, color=c.INK, lw=1.4)
    ax.set_ylim(0, None)
    top = (mean_penalty + weighted)[0]
    ax.annotate("$L_S$", (1.25, 0.86 * top), fontsize=ty.LABEL, va="bottom")
    ax.annotate(r"$\lambda L_T$", (2.2, (mean_penalty + 0.5 * weighted)[1]), xytext=(26, 26),
                textcoords="offset points", fontsize=ty.LABEL,
                arrowprops=dict(arrowstyle="-", color=c.INK_SECONDARY, lw=0.7))
    ax.annotate("$p(m)$", (12, 0.5 * mean_penalty[11]), ha="center", va="center",
                fontsize=ty.LABEL)
    style.panel_label(ax, "b", r"Selection loss $L_S = \lambda L_T + p(m)$, mean of the runs")

    ax = axes[1, 0]
    _band(ax, epochs, penalty, c.SELECTION)
    ax.set_ylim(0, None)
    ax.set_ylabel("mean mask value")
    style.panel_label(ax, "c", "Penalization $p(m)$")

    ax = axes[1, 1]
    count = runs["history_num"]
    _band(ax, epochs, count, c.SELECTION)
    ax.set_yscale("log")
    ax.set_yticks([20, 50, 100, 200, 784], ["20", "50", "100", "200", "784"])
    ax.minorticks_off()
    ax.set_ylabel("pixels above $\\delta$ (log scale)")
    ax.annotate(f"{count[:, -1].min():.0f} to {count[:, -1].max():.0f} pixels\nin epoch 300",
                (300, count[:, -1].mean()), xytext=(-2, 24), textcoords="offset points",
                ha="right", fontsize=ty.NOTE, color=c.INK_SECONDARY, linespacing=1.2)
    style.panel_label(ax, "d", "Pixels in use")
    for ax in axes.flat:
        ax.set_xscale("log")
        ax.set_xlim(1, 300)
        ax.set_xticks([1, 3, 10, 30, 100, 300], ["1", "3", "10", "30", "100", "300"])
        ax.minorticks_off()
        ax.grid(axis="y")
    for ax in axes[1]:
        ax.set_xlabel("epoch (log scale)")
    style.heading(fig, "Losses and subset size during training",
                  "MNIST, digits 3 and 8, seeds 0 to 9. Line: mean of ten runs. Band: smallest "
                  "to largest value. All values are averages over the batches of an epoch.")
    return save_figure(fig, "training_dynamics", output)

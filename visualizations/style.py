"""Matplotlib settings and small helpers shared by all figures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import colors as c
from . import typography as ty


def apply():
    """Set the matplotlib defaults of the DNFS figures."""
    ty.register_fonts()
    plt.rcParams.update({
        "font.family": ty.FAMILY, "font.size": ty.LABEL, "mathtext.fontset": "stix",
        "axes.unicode_minus": True,
        "text.color": c.INK, "axes.labelcolor": c.INK, "axes.edgecolor": c.INK_SECONDARY,
        "xtick.color": c.INK_SECONDARY, "ytick.color": c.INK_SECONDARY,
        "axes.labelsize": ty.LABEL, "xtick.labelsize": ty.TICK, "ytick.labelsize": ty.TICK,
        "legend.fontsize": ty.NOTE, "legend.frameon": False,
        "axes.titlesize": ty.TITLE, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.titlepad": 8, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.grid": False, "grid.color": c.GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "lines.linewidth": 1.8, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "figure.facecolor": c.BACKGROUND, "savefig.facecolor": c.BACKGROUND,
        # Glyphs as outlines: the vector files look the same without the fonts installed.
        "svg.fonttype": "path", "pdf.fonttype": 42,
        "svg.hashsalt": "dnfs",
    })


def figure(height):
    """Return a figure of the common width and the given height in inches."""
    return plt.figure(figsize=(ty.WIDTH, height))


def panel_label(ax, letter, title, x=0.0, y=1.0, dy=8):
    """Write a panel letter and title above the axes, left aligned."""
    ax.annotate(rf"{letter}", (x, y), xycoords="axes fraction", xytext=(0, dy),
                textcoords="offset points", fontsize=ty.TITLE, fontweight="semibold",
                va="bottom", ha="left")
    ax.annotate(title, (x, y), xycoords="axes fraction", xytext=(13, dy),
                textcoords="offset points", fontsize=ty.TITLE - 0.8, va="bottom", ha="left")


def heading(fig, title, note=None, x=0.0125, y=None):
    """Write the figure title and an optional line below it, at the top left."""
    height = fig.get_figheight()
    top = 1 - 0.09 / height if y is None else y
    fig.text(x, top, title, fontsize=ty.TITLE + 1.5, fontweight="semibold", va="top")
    if note:
        fig.text(x, top - 0.235 / height, note, fontsize=ty.NOTE, color=c.INK_SECONDARY,
                 va="top", linespacing=1.15)


def image(ax, values, cmap, vmin, vmax, **kwargs):
    """Show a 28 x 28 image with sharp pixels and no axes."""
    # Pixels are repeated so that viewers which smooth embedded images keep the edges sharp.
    import numpy as np
    big = np.kron(np.asarray(values), np.ones((16, 16)))
    n_rows, n_cols = np.asarray(values).shape
    im = ax.imshow(big, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest",
                   extent=(-0.5, n_cols - 0.5, n_rows - 0.5, -0.5), **kwargs)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(c.GRID)
        spine.set_linewidth(0.8)
    return im


def mark_pixels(ax, indices, color=c.SELECTED, edge=c.INK, lw=0.8, width=28, **kwargs):
    """Draw selected pixels (flat indices) as outlined squares on an image."""
    for i in indices:
        ax.add_patch(plt.Rectangle((i % width - 0.5, i // width - 0.5), 1, 1, facecolor=color,
                                   edgecolor=edge, linewidth=lw, zorder=5, **kwargs))

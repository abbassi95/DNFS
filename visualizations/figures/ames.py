"""Features selected on the Ames housing data and their mask values."""

import numpy as np

from .. import colors as c
from .. import style
from .. import typography as ty
from ..data import load_json, load_npz
from ..export import save_figure

THRESHOLD = 0.01
LABELS = {  # column of the (one-hot encoded) data set: description
    "Gr Liv Area": "Living area above ground",
    "Overall Qual": "Overall quality rating",
    "Total Bsmt SF": "Basement area",
    "Lot Area": "Lot area",
    "Year Built": "Year built",
    "BsmtFin SF 1": "Finished basement area, type 1",
    "Overall Cond": "Overall condition rating",
    "Sale Type_New": "Sale type: new home",
    "Screen Porch": "Screen porch area",
    "MS SubClass": "Dwelling class",
    "Garage Area": "Garage area",
    "MS Zoning_RL": "Zoning: low-density residential",
    "Sale Condition_Normal": "Sale condition: normal",
    "Land Contour_HLS": "Land contour: hillside",
    "Condition 1_Norm": "Proximity to roads and rail: normal",
    "Neighborhood_NridgHt": "Neighborhood: Northridge Heights",
    "Neighborhood_Crawfor": "Neighborhood: Crawford",
    "Bsmt Full Bath": "Full bathrooms in the basement",
    "Mas Vnr Type_Stone": "Masonry veneer: stone",
    "Bsmt Qual_Ex": "Basement height: excellent",
    "Fireplaces": "Number of fireplaces",
}


def ames_features(output=None):
    """Ranking of the 21 selected features, and the mask values of all 276 features."""
    summary = load_json("ames_lambda20_summary.json")
    masks = load_npz("ames_lambda20.npz")["masks"]
    mean = masks[:, masks.shape[1] // 2:].mean(axis=1)
    selected = np.array(summary["selected"])
    names = dict(zip(summary["selected"], summary["names"]))
    order = selected[np.argsort(-mean[selected])]

    fig = style.figure(6.3)
    ax = fig.add_axes((0.315, 0.085, 0.36, 0.765))
    y = np.arange(len(order))
    ax.hlines(y, 0.005, mean[order], color=c.INACTIVE, lw=1.2, zorder=2)
    ax.scatter(mean[order], y, s=46, color=c.SELECTED, edgecolor=c.INK, linewidth=0.7, zorder=3)
    for k, i in enumerate(order):
        ax.annotate(f"{mean[i]:.2f}" if mean[i] >= 0.1 else f"{mean[i]:.3f}", (mean[i], k),
                    xytext=(8, -0.5), textcoords="offset points", va="center",
                    fontsize=ty.NOTE, color=c.INK_SECONDARY)
    ax.set_yticks(y, [LABELS[names[i]] for i in order])
    ax.tick_params(axis="y", length=0, labelcolor=c.INK)
    ax.set_ylim(len(order) - 0.4, -0.7)
    _log_axis(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("mean mask value (log scale)")
    style.panel_label(ax, "a", f"The {len(order)} selected features", x=-0.84, dy=6)

    rest = fig.add_axes((0.79, 0.085, 0.195, 0.765))
    ranked = np.argsort(-mean)
    is_selected = np.isin(ranked, selected)
    rank = np.arange(1, len(ranked) + 1)
    rest.scatter(rank[~is_selected], np.maximum(mean[ranked][~is_selected], 1e-6), s=7,
                 color=c.INACTIVE_LINE, linewidth=0, zorder=2)
    rest.scatter(rank[is_selected], mean[ranked][is_selected], s=11, color=c.SELECTED,
                 edgecolor=c.INK, linewidth=0.3, zorder=3)
    rest.axhline(THRESHOLD, color=c.INK_SECONDARY, lw=1, ls=(0, (5, 3)))
    rest.annotate(r"$\delta$ = 0.01", (276, THRESHOLD), xytext=(0, 4), ha="right",
                  textcoords="offset points", fontsize=ty.NOTE, color=c.INK_SECONDARY)
    rest.set_yscale("log")
    rest.set_yticks([1, 1e-2, 1e-4, 1e-6], ["1", "0.01", "$10^{-4}$", r"$\leq 10^{-6}$"])
    rest.minorticks_off()
    rest.set_xticks([1, 100, 200, 276])
    rest.set_xlabel("rank")
    style.panel_label(rest, "b", "All 276 features", x=-0.33, dy=6)
    style.heading(fig, "Ames housing: features kept by DNFS",
                  "Mask value averaged over the second half of training (one run, "
                  r"$\lambda$ = 20). It shows how much of a feature the task network receives, "
                  "not a causal effect on the price.")
    return save_figure(fig, "ames_features", output)


def _log_axis(ax, axis):
    ax.set_xscale("log")
    ax.set_xlim(0.0085, 1.6)
    ax.set_xticks([0.01, 0.03, 0.1, 0.3, 1], ["0.01", "0.03", "0.1", "0.3", "1"])
    ax.minorticks_off()
    ax.grid(axis=axis)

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
    top, low = 0.845, 0.085

    fig = style.figure(6.0)
    ax = fig.add_axes((0.29, low, 0.37, top - low))
    y = np.arange(len(order))
    # Light lines over the full width guide the eye; on a log axis their length has no meaning.
    ax.hlines(y, 0.0085, 1.6, color=c.GRID, lw=0.8, zorder=1)
    ax.axvline(THRESHOLD, color=c.INK_SECONDARY, lw=1, ls=(0, (5, 3)), zorder=2)
    ax.scatter(mean[order], y, s=50, color=c.SELECTED, edgecolor=c.INK, linewidth=0.8, zorder=3)
    for k, i in enumerate(order):
        ax.annotate(f"{mean[i]:.2f}" if mean[i] >= 0.1 else f"{mean[i]:.3f}", (mean[i], k),
                    xytext=(8, -0.5), textcoords="offset points", va="center",
                    fontsize=ty.NOTE, color=c.INK_SECONDARY, zorder=4,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    ax.set_yticks(y, [LABELS[names[i]] for i in order])
    ax.tick_params(axis="y", length=0, labelcolor=c.INK)
    ax.set_ylim(len(order) - 0.4, -0.7)
    ax.set_xscale("log")
    ax.set_xlim(0.0085, 1.6)
    ax.set_xticks([0.01, 0.03, 0.1, 0.3, 1], ["0.01", "0.03", "0.1", "0.3", "1"])
    ax.minorticks_off()
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("mean mask value (log scale)")

    rest = fig.add_axes((0.765, low, 0.22, top - low))
    ranked = np.argsort(-mean)
    is_selected = np.isin(ranked, selected)
    rank = np.arange(1, len(ranked) + 1)
    floor = 1e-6
    rest.scatter(rank[~is_selected], np.maximum(mean[ranked][~is_selected], floor), s=11,
                 color=c.INACTIVE_LINE, linewidth=0, zorder=4)
    rest.scatter(rank[is_selected], mean[ranked][is_selected], s=16, color=c.SELECTED,
                 edgecolor=c.INK, linewidth=0.4, zorder=3)
    rest.axhline(THRESHOLD, color=c.INK_SECONDARY, lw=1, ls=(0, (5, 3)), zorder=2)
    near = int(np.sum(mean > THRESHOLD)) - len(selected)
    nothing = int(np.sum(mean <= floor))
    rest.annotate(r"$\delta$ = 0.01", (276, THRESHOLD), xytext=(0, -4), ha="right",
                  va="top", textcoords="offset points", fontsize=ty.NOTE, color=c.INK_SECONDARY)
    rest.annotate(f"{near} more are above $\\delta$\non average, but not in\nenough epochs",
                  (34, 0.0125), xytext=(18, 36), textcoords="offset points", fontsize=ty.NOTE,
                  color=c.INK_SECONDARY, linespacing=1.15, va="center",
                  arrowprops=dict(arrowstyle="-", color=c.INACTIVE_LINE, lw=0.8, shrinkA=2,
                                  shrinkB=2))
    rest.annotate(f"{nothing} features at $10^{{-6}}$\nor below", (276, floor), xytext=(0, 7),
                  ha="right", textcoords="offset points", fontsize=ty.NOTE,
                  color=c.INK_SECONDARY, linespacing=1.15)
    rest.set_yscale("log")
    rest.set_yticks([1, 1e-2, 1e-4, 1e-6], ["1", "0.01", "$10^{-4}$", "$10^{-6}$"])
    rest.minorticks_off()
    rest.set_xlim(-6, 280)
    rest.set_xticks([1, 100, 200, 276])
    rest.set_xlabel("rank")
    style.panel_title(fig, 0.0125, top + 0.02, "a", f"The {len(order)} selected features")
    style.panel_title(fig, 0.715, top + 0.02, "b", "All 276 features")
    style.heading(fig, "Ames housing: living area and overall quality dominate the mask",
                  "Mask value averaged over the second half of training (one run, "
                  r"$\lambda$ = 20). It shows how much of a feature the task network receives, "
                  "not a causal effect on the price.")
    return save_figure(fig, "ames_features", output)

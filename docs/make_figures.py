"""Make the figures and animations in docs/figures from the data in docs/data.

    python docs/make_figures.py

Needs matplotlib and pillow (pip install matplotlib pillow). docs/data/README.md
lists the runs the data come from.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dnfs import select_features

DATA = ROOT / "docs" / "data"
OUT = ROOT / "docs" / "figures"

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

TASKS = {
    "reg": "Regression, linear",
    "cls": "Classification, linear",
    "reg-nl": "Regression, non-linear",
    "cls-nl": "Classification, non-linear",
}
SETTINGS = {  # (lambda, delta)
    "paper": {"reg": (2, 0.01), "cls": (3, 0.01), "reg-nl": (2, 0.01), "cls-nl": (3, 0.01)},
    "tuned": {"reg": (20, 0.2), "cls": (10, 0.2), "reg-nl": (20, 0.2), "cls-nl": (1, 0.02)},
}
FEATURE_COLORS = [BLUE] * 4 + [GRAY] + [ORANGE] * 4 + [GRAY]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.facecolor": "white", "savefig.facecolor": "white",
    "axes.titlesize": 10.5, "axes.titleweight": "normal", "legend.frameon": False,
})


def load_json(name):
    with open(DATA / name) as f:
        return json.load(f)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def box(ax, xy, w, h, text, color):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=color, ec="none", alpha=0.95))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", color="white",
            fontsize=10.5)


def arrow(ax, a, b, text=None, offset=(0, 0.12)):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=INK2, lw=1.4))
    if text:
        ax.text((a[0] + b[0]) / 2 + offset[0], (a[1] + b[1]) / 2 + offset[1], text,
                ha="center", va="center", fontsize=9.5, color=INK)


def method_diagram():
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.8)
    ax.axis("off")
    ax.text(0.35, 3.0, "batch $x$", ha="center", va="center")
    ax.text(0.35, 0.8, "shuffled\nbatch $x'$", ha="center", va="center")
    box(ax, (1.2, 0.35), 2.0, 0.9, r"selection net $\Gamma$", AQUA)
    ax.text(3.85, 1.55, r"mask $m=\Gamma(x')$" "\n" r"$m\in[0,1]^{B\times d}$", ha="left", va="center",
            fontsize=9.5)
    ax.add_patch(plt.Circle((4.0, 3.0), 0.22, fc="white", ec=INK2, lw=1.4))
    ax.text(4.0, 3.0, r"$\odot$", ha="center", va="center", fontsize=13)
    box(ax, (5.2, 2.55), 2.0, 0.9, r"task net $\Pi$", BLUE)
    ax.text(8.6, 3.0, r"$L_T = l(\Pi(m \odot x), y)$", ha="center", va="center")
    ax.text(8.0, 0.8, r"$L_S = \lambda\, L_T + p(m)$", ha="center", va="center")
    arrow(ax, (0.8, 3.0), (3.78, 3.0))
    arrow(ax, (0.8, 0.8), (1.2, 0.8))
    arrow(ax, (3.2, 0.8), (4.0, 2.78))
    arrow(ax, (4.22, 3.0), (5.2, 3.0), r"$m \odot x$")
    arrow(ax, (7.2, 3.0), (7.55, 3.0))
    arrow(ax, (8.6, 2.75), (8.3, 1.05))
    arrow(ax, (7.05, 0.8), (3.2, 0.55), "update $\\Gamma$ with $\\nabla L_S$", offset=(0, -0.3))
    ax.text(6.2, 2.2, r"update $\Pi$ with $\nabla L_T$" "\n(one step per batch)",
            ha="center", va="center", fontsize=9, color=INK2)
    save(fig, "method.png")


def synthetic_animation():
    data = np.load(DATA / "synthetic_masks_seeds15-24.npz")
    seed_index = 0  # seed 15, the first held-out seed
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), sharey=True)
    bars, titles = [], []
    for ax, task in zip(axes.flat, TASKS):
        masks = data[f"{task}__tuned"][seed_index]
        lam, delta = SETTINGS["tuned"][task]
        b = ax.bar(range(10), masks[:, 0], color=FEATURE_COLORS, width=0.7)
        ax.axhline(delta, color=INK, lw=1, ls="--")
        ax.text(9.6, delta, rf" $\delta$={delta:g}", va="bottom", ha="right", fontsize=8.5,
                color=INK)
        ax.set_xticks(range(10), [f"x{i}" for i in range(10)])
        ax.set_ylim(0, 1.05)
        ax.grid(axis="x", visible=False)
        bars.append((b, masks))
        titles.append(ax.set_title(rf"{TASKS[task]} ($\lambda$={lam:g})"))
        ax.set_meta = (task, lam)
    axes[0, 0].set_ylabel("mask value")
    axes[1, 0].set_ylabel("mask value")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE, GRAY)]
    fig.legend(handles, ["x0-x3 (independent)", "x5-x8 (functions of x0-x3)",
                         "x4, x9 (noise)"], loc="lower center", ncol=3)
    suptitle = fig.suptitle("DNFS mask on the synthetic data, epoch 400 of 400 (seed 15)")
    fig.tight_layout(rect=(0, 0.06, 1, 0.97), h_pad=1.5)
    frames = list(range(0, 400, 4)) + [399] * 12

    def update(epoch):
        for (b, masks), title, ax in zip(bars, titles, axes.flat):
            for rect, h in zip(b, masks[:, epoch]):
                rect.set_height(h)
            task, lam = ax.set_meta
            title.set_text(rf"{TASKS[task]} ($\lambda$={lam:g})")
        suptitle.set_text(f"DNFS mask on the synthetic data, epoch {epoch + 1} of 400 (seed 15)")
        return []

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    OUT.mkdir(parents=True, exist_ok=True)
    anim.save(OUT / "synthetic_masks.gif", writer=PillowWriter(fps=12), dpi=90)
    plt.close(fig)
    print("wrote", OUT / "synthetic_masks.gif")


def convergence():
    data = np.load(DATA / "synthetic_masks_seeds15-24.npz")
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), sharex=True)
    for ax, task in zip(axes.flat, TASKS):
        for name, color, label in [("paper", GRAY, "Table E.7 settings"),
                                   ("tuned", BLUE, "version 1.1 settings")]:
            lam, delta = SETTINGS[name][task]
            counts = (data[f"{task}__{name}"] > delta).sum(axis=1)  # seeds x epochs
            epochs = np.arange(1, counts.shape[1] + 1)
            ax.fill_between(epochs, counts.min(0), counts.max(0), color=color, alpha=0.18, lw=0)
            ax.plot(epochs, counts.mean(0), color=color, lw=2,
                    label=rf"{label} ($\lambda$={lam:g}, $\delta$={delta:g})")
        ax.axhline(4, color=INK, lw=1, ls=":")
        ax.set_title(TASKS[task])
        ax.set_ylim(0, 13.8)
        ax.set_yticks(range(0, 11, 2))
        ax.legend(loc="upper right", fontsize=8.5)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"features with $m_i > \delta$")
    for ax in axes[1]:
        ax.set_xlabel("epoch")
    fig.suptitle("Number of features above the threshold per epoch, seeds 15 to 24 "
                 "(line: mean, band: min to max; dotted: minimal subset size 4)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "convergence.png")


def heldout_comparison():
    df = pd.read_csv(DATA / "heldout_seeds15-24.csv")
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(len(TASKS))
    for k, (name, color, label) in enumerate([("paper", GRAY, "Table E.7 settings (v1.0)"),
                                              ("tuned", BLUE, "version 1.1 settings")]):
        vals = []
        for task in TASKS:
            lam, delta = SETTINGS[name][task]
            row = df[(df.task == task) & (df["lambda"] == lam) & (df.delta == delta)
                     & (df.p == 0.75)].iloc[0]
            vals.append(100 * row.optimal)
        pos = x + (k - 0.5) * 0.36
        ax.bar(pos, vals, width=0.34, color=color, label=label)
        for p_, v in zip(pos, vals):
            ax.text(p_, v + 1.5, f"{v:.0f} %", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [t.replace(", ", "\n") for t in TASKS.values()])
    ax.set_ylabel("optimal subsets (%)")
    ax.set_ylim(0, 112)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.18))
    ax.set_title("Ten held-out seeds (15 to 24), p = 0.75", pad=28)
    save(fig, "heldout_comparison.png")


def parameter_study():
    df = pd.read_csv(DATA / "sweep_seeds0-14.csv")
    df = df[df.p == 0.75]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.8), sharey=True)
    for ax, task in zip(axes, TASKS):
        piv = df[df.task == task].pivot_table(index="lambda", columns="delta", values="optimal")
        im = ax.imshow(100 * piv.values, cmap=SEQ, vmin=0, vmax=100, aspect="auto",
                       origin="lower")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = 100 * piv.values[i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if v > 60 else INK)
        lam, delta = SETTINGS["tuned"][task]
        i, j = list(piv.index).index(lam), list(piv.columns).index(delta)
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=ORANGE, lw=2))
        ax.set_xticks(range(piv.shape[1]), [f"{d:g}" for d in piv.columns], fontsize=8)
        ax.set_yticks(range(piv.shape[0]), [f"{v:g}" for v in piv.index], fontsize=8)
        ax.set_xlabel(r"threshold $\delta$")
        ax.set_title(TASKS[task])
        ax.grid(False)
    axes[0].set_ylabel(r"$\lambda$")
    cb = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
    cb.set_label("optimal subsets (%)")
    fig.suptitle("Parameter study on seeds 0 to 14 (5 to 15 runs per cell); "
                 "outlined: version 1.1 setting", fontsize=10, y=1.02)
    save(fig, "parameter_study.png")


def mnist_figures():
    d = np.load(DATA / "mnist_lambda10.npz")
    masks = d["masks"].astype(np.float32)
    epochs = masks.shape[1]
    selected = select_features(masks, epochs, 0.01)
    mean_image = d["mean_image"].reshape(28, 28)

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), gridspec_kw={"width_ratios": [1, 1.5]})
    im = axes[0].imshow(masks[:, 0].reshape(28, 28), cmap=SEQ, vmin=0, vmax=1)
    axes[0].axis("off")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.03).set_label("mask value")
    axes[1].plot(np.arange(1, epochs + 1), d["num"], color=BLUE, lw=2)
    marker, = axes[1].plot([1], [d["num"][0]], "o", color=BLUE, ms=8, mec="white", mew=2)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel(r"pixels with $m_i > 0.01$")
    axes[1].set_yscale("log")
    axes[1].set_yticks([50, 100, 200, 400, 784], ["50", "100", "200", "400", "784"])
    axes[1].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    title = fig.suptitle("")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    frames = list(range(40)) + list(range(40, epochs, 4)) + [epochs - 1] * 12

    def update(e):
        im.set_data(masks[:, e].reshape(28, 28))
        marker.set_data([e + 1], [d["num"][e]])
        title.set_text(f"MNIST, lambda = 10: mask after epoch {e + 1} of {epochs}, "
                       f"{int(d['num'][e])} pixels above 0.01")
        return []

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(OUT / "mnist_mask.gif", writer=PillowWriter(fps=12), dpi=90)
    plt.close(fig)
    print("wrote", OUT / "mnist_mask.gif")

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6))
    axes[0].imshow(mean_image, cmap="Greys")
    axes[0].set_title("mean of all 70,000 digits")
    rgba = np.zeros((784, 4))
    rgba[selected] = matplotlib.colors.to_rgba(ORANGE)
    axes[1].imshow(mean_image, cmap="Greys", alpha=0.5)
    axes[1].imshow(rgba.reshape(28, 28, 4))
    axes[1].set_title(f"{len(selected)} selected pixels (of 784)")
    for ax in axes:
        ax.axis("off")
    save(fig, "mnist_selected.png")


def benchmarks():
    mn = load_json("mnist_lambda10_summary.json")
    am = load_json("ames_lambda20_summary.json")
    bh = load_json("basehock_lambda2_summary.json")
    panels = [
        ("MNIST", mn, "accuracy", 100, "validation accuracy (%)", (90, 100)),
        ("Ames housing", am, "mae", 1, "validation MAE ($)", None),
        ("20 Newsgroups (Basehock script)", bh, "accuracy", 100, "validation accuracy (%)",
         (90, 100)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (name, s, metric, scale, ylabel, ylim) in zip(axes, panels):
        sel = s["thresholds"][next(iter(s["thresholds"]))]
        x = np.arange(2)
        for k, (model, label) in enumerate([("task_model", "task network"), ("svm", "SVM/SVR")]):
            key = f"{model}_{metric}"
            vals = [scale * s["all_features"][key], scale * sel[key]]
            pos = x + (k - 0.5) * 0.36
            ax.bar(pos, vals, width=0.34, color=[BLUE, ORANGE][k], label=label)
            for p_, v in zip(pos, vals):
                # round half up, as in the README table (0.9525 -> 95.3)
                txt = f"{v:,.0f}" if metric == "mae" else f"{np.floor(10 * v + 0.5) / 10:.1f}"
                ax.text(p_, v, txt, ha="center", va="bottom", fontsize=8.5)
        n_all = {"MNIST": 784, "Ames housing": 276}.get(name, 20000)
        ax.set_xticks(x, [f"all {n_all:,} features", f"{sel['n_selected']} selected"])
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(*ylim)
        ax.grid(axis="x", visible=False)
        ax.set_title(name)
    axes[0].legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Retrained models on all and on the DNFS-selected features (single runs, "
                 "seed 0)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "benchmarks.png")


def ames_features():
    d = np.load(DATA / "ames_lambda20.npz")
    s = load_json("ames_lambda20_summary.json")
    masks = d["masks"].astype(np.float32)
    epochs = int(np.count_nonzero(d["num"])) or masks.shape[1]
    sel = np.array(s["selected"])
    avg = masks[sel, epochs // 2:epochs].mean(axis=1)
    order = np.argsort(avg)
    names = [s["names"][i] for i in order]
    fig, ax = plt.subplots(figsize=(7, 5.4))
    ax.barh(range(len(sel)), avg[order], color=BLUE, height=0.7)
    ax.set_yticks(range(len(sel)), names, fontsize=8.5)
    ax.set_xlabel("mean mask value over the second half of training")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Ames housing: the {len(sel)} features selected from 276 (lambda = 20)")
    save(fig, "ames_features.png")


if __name__ == "__main__":
    method_diagram()
    convergence()
    heldout_comparison()
    parameter_study()
    benchmarks()
    ames_features()
    mnist_figures()
    synthetic_animation()

"""Make the figures and animations in docs/figures from the data in docs/data.

    python docs/make_figures.py

Needs matplotlib and pillow (pip install matplotlib pillow). docs/data/README.md
lists the runs the data come from.
"""

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.collections

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dnfs import generate_data, select_features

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
SETTINGS = {"reg": (20, 0.2), "cls": (10, 0.2), "reg-nl": (20, 0.2), "cls-nl": (1, 0.02)}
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


RED = "#d9483b"
DIV = matplotlib.colors.LinearSegmentedColormap.from_list("div", [BLUE, "#efefef", RED])
AQUA_DARK, BLUE_LIGHT, AQUA_LIGHT = "#00866b", "#eaf3fd", "#e6f7f3"
CELL = 0.3  # size of one matrix cell in axis units
B, D = 8, 10


def mix(color, value):
    """Blend white and color; value 0 gives white, 1 gives color."""
    c = np.array(matplotlib.colors.to_rgb(color))
    return tuple(1 - value * (1 - c))


def matrix(ax, x0, y0, values, title, title_above=True, row_ids=None):
    im = ax.imshow(values, cmap=DIV, vmin=-2.2, vmax=2.2, interpolation="nearest",
                   extent=(x0, x0 + D * CELL, y0, y0 + B * CELL), zorder=2)
    for k in range(D + 1):
        ax.plot([x0 + k * CELL] * 2, [y0, y0 + B * CELL], color="white", lw=1.2, zorder=3)
    for k in range(B + 1):
        ax.plot([x0, x0 + D * CELL], [y0 + k * CELL] * 2, color="white", lw=1.2, zorder=3)
    ids = []
    for r in range(B):
        ids.append(ax.text(x0 - 0.12, y0 + (B - r - 0.5) * CELL, "", ha="right", va="center",
                           fontsize=7, color=INK2))
    ty = y0 + B * CELL + 0.45 if title_above else y0 - 0.35
    ax.text(x0 + D * CELL / 2, ty, title, ha="center", va="center", fontsize=11)
    return im, ids


def column_labels(ax, x0, y):
    return [ax.text(x0 + (i + 0.5) * CELL, y, f"x{i}", ha="center", va="bottom", fontsize=7,
                    color=INK2) for i in range(D)]


def network(ax, xs, sizes, yc, color, light, label, label_y):
    """Draw a fully connected network; return input edges, input nodes and output nodes."""
    pad = 0.35
    span = (max(sizes) - 1) * 0.26
    ax.add_patch(FancyBboxPatch((xs[0] - pad, yc - span / 2 - pad), xs[-1] - xs[0] + 2 * pad,
                                span + 2 * pad, boxstyle="round,pad=0,rounding_size=0.25",
                                fc=light, ec="none", zorder=0))
    pos = [[(x, yc + (j - (n - 1) / 2) * 0.26) for j in range(n)] for x, n in zip(xs, sizes)]
    first_edges = []
    for layer, (a, b) in enumerate(zip(pos[:-1], pos[1:])):
        segs = [[p, q] for p in a for q in b]
        lc = matplotlib.collections.LineCollection(segs, colors=[(0.55, 0.55, 0.55, 0.25)],
                                                   lw=0.5, zorder=1)
        ax.add_collection(lc)
        if layer == 0:
            first_edges = lc
    nodes = []
    for layer in pos:
        nodes.append([ax.add_patch(plt.Circle(p, 0.095, fc=color, ec="white", lw=0.8, zorder=4))
                      for p in layer])
    ax.text((xs[0] + xs[-1]) / 2, label_y, label, ha="center", va="center", fontsize=11)
    return first_edges, nodes[0], nodes[-1], sizes[1]


def flow(ax, a, b, rad=0.0, dashed=False, color=INK2, lw=1.5):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}",
                                 linestyle=(0, (4, 3)) if dashed else "-", zorder=5,
                                 shrinkA=0, shrinkB=0))


def loss_box(ax, xy, w, h, formula, label, color):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0,rounding_size=0.2", fc="white",
                                ec=color, lw=1.6, zorder=2))
    ax.text(xy[0] + w / 2, xy[1] + h * 0.62, formula, ha="center", va="center", fontsize=12.5)
    ax.text(xy[0] + w / 2, xy[1] + h * 0.24, label, ha="center", va="center", fontsize=8.5,
            color=INK2)


def method_animation():
    """Schematic of DNFS driven by a real run (linear synthetic regression, seed 15)."""
    masks = np.load(DATA / "synthetic_masks_seeds15-24.npz")["reg"][0]  # (10, 400)
    lam, delta = SETTINGS["reg"]
    df = generate_data(linear=True, classification=False)
    X = df[[f"x{i}" for i in range(D)]].to_numpy()
    X = (X - X.mean(0)) / X.std(0)  # standardised for display only
    rng = np.random.default_rng(0)

    fig = plt.figure(figsize=(14, 7.8))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(-0.2, 21.4)
    ax.set_ylim(-1.35, 10.7)
    ax.set_aspect("equal")
    ax.axis("off")

    # inputs
    im_x, ids_x = matrix(ax, 0.9, 6.3, np.zeros((B, D)), r"batch $x \in \mathbb{R}^{B \times d}$")
    column_labels(ax, 0.9, 6.3 + B * CELL + 0.02)
    im_s, ids_s = matrix(ax, 0.9, 1.3, np.zeros((B, D)), "shuffled batch $x'$",
                         title_above=False)
    flow(ax, (2.4, 6.1), (2.4, 3.95))
    ax.text(2.6, 5.02, "new random\nrow order", ha="left", va="center", fontsize=8.5,
            color=INK2)

    # selection network and mask
    _, _, out_g, _ = network(ax, [4.9, 5.75, 6.6, 7.45], [10, 7, 7, 10], 2.5, AQUA,
                                   AQUA_LIGHT, r"selection network $\Gamma$", 4.35)
    flow(ax, (4.05, 2.5), (4.5, 2.5))
    flow(ax, (7.9, 2.5), (8.35, 2.5))
    mx0, my0, mh = 8.5, 1.3, B * CELL
    ax.add_patch(plt.Rectangle((mx0, my0), D * CELL, mh, fc="#f7f7f7", ec="none", zorder=1))
    bars = [ax.add_patch(plt.Rectangle((mx0 + (i + 0.12) * CELL, my0), 0.76 * CELL, 0,
                                       fc=AQUA, ec="none", zorder=2)) for i in range(D)]
    ax.plot([mx0, mx0 + D * CELL], [my0 + delta * mh] * 2, color=INK, lw=0.9, ls="--", zorder=3)
    ax.text(mx0 + D * CELL + 0.08, my0 + delta * mh, r"$\delta$", ha="left", va="center",
            fontsize=9)
    ax.text(mx0 - 0.08, my0 + mh, "1", ha="right", va="center", fontsize=7, color=INK2)
    ax.text(mx0 - 0.08, my0, "0", ha="right", va="center", fontsize=7, color=INK2)
    mask_labels = column_labels(ax, mx0, my0 - 0.3)
    for t in mask_labels:
        t.set_va("top")
    ax.text(mx0 + D * CELL / 2, my0 - 0.62, r"mask $m = \Gamma(x')$, mean over the batch",
            ha="center", va="top", fontsize=11)

    # product and task network
    ox, oy = 10.0, 7.5
    ax.add_patch(plt.Circle((ox, oy), 0.27, fc="white", ec=INK2, lw=1.5, zorder=4))
    ax.text(ox, oy, r"$\odot$", ha="center", va="center", fontsize=15, zorder=5)
    flow(ax, (4.05, oy), (ox - 0.3, oy))
    flow(ax, (ox, my0 + mh + 0.15), (ox, oy - 0.3))
    flow(ax, (ox + 0.3, oy), (10.65, oy))
    im_m, _ = matrix(ax, 10.8, 6.3, np.zeros((B, D)), r"masked batch $m \odot x$")
    masked_labels = column_labels(ax, 10.8, 6.3 + B * CELL + 0.02)
    edges_p, in_p, _, n_hidden = network(ax, [14.85, 15.7, 16.55, 17.4], [10, 8, 5, 1], oy,
                                         BLUE, BLUE_LIGHT, r"task network $\Pi$", 9.4)
    flow(ax, (14.0, oy), (14.45, oy))

    # losses and updates
    loss_box(ax, (18.35, 6.85), 2.8, 1.3, r"$L_T = l(\Pi(m \odot x), y)$", "task loss", BLUE)
    loss_box(ax, (18.35, 1.85), 2.8, 1.3, r"$L_S = \lambda L_T + p(m)$", "selection loss",
             AQUA_DARK)
    flow(ax, (17.65, oy), (18.3, oy))
    flow(ax, (19.75, 6.8), (19.75, 3.2))
    ax.text(19.9, 5.0, r"$\times\,\lambda$", ha="left", va="center", fontsize=10)
    flow(ax, (11.75, 2.5), (18.3, 2.5))
    ax.text(15.0, 2.7, r"$p(m)$ = mean of the mask", ha="center", va="bottom", fontsize=9.5)
    flow(ax, (19.75, 8.2), (17.55, 8.85), rad=0.45, dashed=True, color=ORANGE)
    ax.text(19.5, 9.3, r"update $\Pi$ with $\nabla L_T$", ha="center", va="center",
            fontsize=9.5, color=ORANGE)
    flow(ax, (19.75, 1.8), (6.15, 0.95), rad=-0.22, dashed=True, color=ORANGE)
    ax.text(13.0, -0.75, r"update $\Gamma$ with $\nabla L_S$", ha="center", va="center",
            fontsize=9.5, color=ORANGE)

    epoch_text = ax.text(21.3, 10.45, "", ha="right", va="center", fontsize=10, color=INK2)
    ax.text(0.2, 10.45, "DNFS: one training step per batch", ha="left", va="center",
            fontsize=13)

    state = {"batch": None}

    def new_batch():
        rows = rng.choice(len(X), B, replace=False)
        perm = rng.permutation(B)
        state["batch"] = (X[rows], perm)

    def draw(epoch, frame):
        if state["batch"] is None or frame % 4 == 0:
            new_batch()
        xb, perm = state["batch"]
        m = masks[:, epoch]
        im_x.set_data(xb)
        im_s.set_data(xb[perm])
        im_m.set_data(xb * m)
        for r in range(B):
            ids_x[r].set_text(str(r + 1))
            ids_s[r].set_text(str(perm[r] + 1))
        for i in range(D):
            bars[i].set_height(m[i] * mh)
            on = m[i] > delta
            for t in (mask_labels[i], masked_labels[i]):
                t.set_color(INK if on else "#bbbbbb")
                t.set_fontweight("bold" if on else "normal")
            in_p[i].set_facecolor(mix(BLUE, 0.15 + 0.85 * m[i]))
            out_g[i].set_facecolor(mix(AQUA, 0.15 + 0.85 * m[i]))
        edges_p.set_colors([(0.15, 0.49, 0.88, 0.05 + 0.45 * m[i])
                            for i in range(D) for _ in range(n_hidden)])
        epoch_text.set_text(rf"linear synthetic regression, $\lambda$ = {lam:g}, "
                            f"epoch {epoch + 1} of {masks.shape[1]}")
        return []

    draw(masks.shape[1] - 1, 0)
    save(fig, "method.png")

    frames = list(range(0, 120, 3)) + list(range(120, 400, 8)) + [399] * 15
    anim = FuncAnimation(fig, lambda k: draw(frames[k], k), frames=len(frames), blit=False)
    anim.save(OUT / "method.gif", writer=PillowWriter(fps=8), dpi=72)
    plt.close(fig)
    print("wrote", OUT / "method.gif")


def synthetic_animation():
    data = np.load(DATA / "synthetic_masks_seeds15-24.npz")
    seed_index = 0  # seed 15, the first held-out seed
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), sharey=True)
    bars, titles = [], []
    for ax, task in zip(axes.flat, TASKS):
        masks = data[task][seed_index]
        lam, delta = SETTINGS[task]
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
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), sharex=True, sharey=True)
    for ax, task in zip(axes.flat, TASKS):
        lam, delta = SETTINGS[task]
        counts = (data[task] > delta).sum(axis=1)  # seeds x epochs
        epochs = np.arange(1, counts.shape[1] + 1)
        ax.fill_between(epochs, counts.min(0), counts.max(0), color=BLUE, alpha=0.18, lw=0)
        ax.plot(epochs, counts.mean(0), color=BLUE, lw=2)
        ax.axhline(4, color=INK, lw=1, ls=":")
        ax.set_title(rf"{TASKS[task]} ($\lambda$={lam:g}, $\delta$={delta:g})")
        ax.set_ylim(0, 10.5)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"features with $m_i > \delta$")
    for ax in axes[1]:
        ax.set_xlabel("epoch")
    fig.suptitle("Number of features above the threshold per epoch, seeds 15 to 24 "
                 "(line: mean, band: min to max, dotted: 4 features)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "convergence.png")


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
        lam, delta = SETTINGS[task]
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
                 "outlined: default setting", fontsize=10, y=1.02)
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


def mnist_pair_figures(a=3, b=9):
    """Selection on MNIST restricted to the digits a and b (lambda = 1.44)."""
    name = f"mnist{a}{b}"
    d = np.load(DATA / f"{name}_lambda1.44.npz")
    s = load_json(f"{name}_lambda1.44_summary.json")
    masks = d["masks"].astype(np.float32)
    epochs = masks.shape[1]
    selected = np.array(s["selected"])
    diff = (d[f"mean{b}"] - d[f"mean{a}"]).reshape(28, 28)
    lim = np.abs(diff).max()
    acc_all = 100 * s["all_features"]["task_model_accuracy"]
    acc_sel = 100 * s["thresholds"]["0.01"]["task_model_accuracy"]

    def overlay(ax, sel, title):
        ax.imshow(diff, cmap=DIV, vmin=-lim, vmax=lim, alpha=0.45)
        rgba = np.zeros((784, 4))
        rgba[sel] = matplotlib.colors.to_rgba(INK)
        ax.imshow(rgba.reshape(28, 28, 4))
        ax.set_title(title)
        ax.axis("off")

    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.6))
    for ax, img, title in [(axes[0], d[f"mean{a}"], f"mean of all {a}s"),
                           (axes[1], d[f"mean{b}"], f"mean of all {b}s")]:
        ax.imshow(img.reshape(28, 28), cmap="Greys")
        ax.set_title(title)
        ax.axis("off")
    axes[2].imshow(diff, cmap=DIV, vmin=-lim, vmax=lim)
    axes[2].set_title(f"mean {b} minus mean {a}\n(red: darker in {b}s, blue: darker in {a}s)")
    axes[2].axis("off")
    overlay(axes[3], selected, f"{len(selected)} pixels selected by DNFS")
    fig.suptitle(f"MNIST, {a} against {b} (lambda = 1.44): accuracy {acc_sel:.1f} % with the "
                 f"selected pixels, {acc_all:.1f} % with all 784", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, f"{name}_selected.png")

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), gridspec_kw={"width_ratios": [1, 1.5]})
    axes[0].imshow(diff, cmap=DIV, vmin=-lim, vmax=lim, alpha=0.45)
    mask_im = axes[0].imshow(np.zeros((28, 28, 4)))
    axes[0].axis("off")
    axes[1].plot(np.arange(1, epochs + 1), d["num"], color=BLUE, lw=2)
    marker, = axes[1].plot([1], [d["num"][0]], "o", color=BLUE, ms=8, mec="white", mew=2)
    axes[1].set_yscale("log")
    axes[1].set_yticks([10, 20, 50, 100, 200, 400, 784],
                       ["10", "20", "50", "100", "200", "400", "784"])
    axes[1].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel(r"pixels with $m_i > 0.01$")
    title = fig.suptitle("")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    ink = np.array(matplotlib.colors.to_rgb(INK))
    frames = list(range(40)) + list(range(40, epochs, 4)) + [epochs - 1] * 12

    def update(e):
        rgba = np.zeros((784, 4))
        rgba[:, :3] = ink
        rgba[:, 3] = np.clip(masks[:, e], 0, 1)
        mask_im.set_data(rgba.reshape(28, 28, 4))
        marker.set_data([e + 1], [d["num"][e]])
        title.set_text(f"MNIST, {a} against {b}: mask after epoch {e + 1} of {epochs}, "
                       f"{int(d['num'][e])} pixels above 0.01")
        return []

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(OUT / f"{name}_mask.gif", writer=PillowWriter(fps=12), dpi=90)
    plt.close(fig)
    print("wrote", OUT / f"{name}_mask.gif")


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
    method_animation()
    convergence()
    parameter_study()
    benchmarks()
    ames_features()
    mnist_figures()
    mnist_pair_figures(3, 8)
    synthetic_animation()

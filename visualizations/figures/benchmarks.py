"""Scores with all and with the selected features on the benchmark data."""

from .. import colors as c
from .. import style
from .. import typography as ty
from ..data import load_json, percent, scores
from ..export import save_figure

DATASETS = [  # name, summary, metric, number of features, unit
    ("MNIST, ten digits", "mnist_lambda10_summary.json", "accuracy", 784, "pixels"),
    ("MNIST, 3 vs. 8", "mnist38_lambda1.44_summary.json", "accuracy", 784, "pixels"),
    ("20 Newsgroups", "basehock_lambda2_summary.json", "accuracy", 20000, "terms"),
    ("Ames housing", "ames_lambda20_summary.json", "mae", 276, "features"),
]
MARKERS = {"task network": "o", "SVM": "s"}
ALL = dict(ms=7.5, mfc="white", mec=c.INK_SECONDARY, mew=1.5)
KEPT = dict(ms=7.5, mfc=c.SELECTED, mec=c.INK, mew=0.8)


def _pair(ax, y, model, before, after, label):
    """Two connected markers with their values: hollow for all, amber for selected features."""
    ax.plot([before, after], [y, y], color=c.INACTIVE, lw=2.2, zorder=2)
    ax.plot(before, y, MARKERS[model], zorder=3, **ALL)
    ax.plot(after, y, MARKERS[model], zorder=4, **KEPT)
    low, high = min(before, after), max(before, after)
    for value, offset, ha in [(low, -8, "right"), (high, 8, "left")]:
        ax.annotate(label(value), (value, y), xytext=(offset, -0.5), textcoords="offset points",
                    ha=ha, va="center", fontsize=ty.NOTE,
                    color=c.INK if value == after else c.INK_SECONDARY,
                    fontweight="semibold" if value == after else "normal")


def benchmarks(output=None):
    """Share of features kept, and accuracy or error before and after the selection."""
    fig = style.figure(4.25)
    # The accuracy rows and the error row are separate axes, because their units differ.
    left, middle, step = (0.185, 0.235), (0.505, 0.48), 0.135
    upper, lower = (0.36, 3 * step), (0.115, step)
    share = [fig.add_axes((left[0], y, left[1], h)) for y, h in (upper, lower)]
    score = [fig.add_axes((middle[0], y, middle[1], h)) for y, h in (upper, lower)]

    for row, (name, file, metric, total, unit) in enumerate(DATASETS):
        summary = load_json(file)
        kept = summary["n_selected"]
        block, y = (0, 2 - row) if metric == "accuracy" else (1, 0)
        ax = share[block]
        ax.barh(y - 0.14, 100 * kept / total, height=0.24, color=c.SELECTED, edgecolor=c.INK,
                linewidth=0.7, zorder=2)
        ax.annotate(f"{kept}", (0, y + 0.07), fontsize=ty.TITLE + 1, fontweight="semibold",
                    xytext=(0, 0), textcoords="offset points", va="bottom")
        ax.annotate(f"of {total:,} {unit}", (0, y + 0.07), xytext=(8 * len(str(kept)) + 3, 0.6),
                    textcoords="offset points", fontsize=ty.NOTE, va="bottom",
                    color=c.INK_SECONDARY)
        ax.annotate(f"{100 * kept / total:.1f} %", (100 * kept / total, y - 0.14), xytext=(5, -0.5),
                    textcoords="offset points", va="center", fontsize=ty.NOTE)
        ax.annotate(name, (0, y), xycoords=("axes fraction", "data"), xytext=(-107, 0),
                    textcoords="offset points", va="center", fontsize=ty.LABEL,
                    fontweight="semibold")
        for k, (model, (before, after)) in enumerate(scores(summary, metric).items()):
            if metric == "accuracy":
                _pair(score[0], y + 0.18 - 0.36 * k, model, 100 * before, 100 * after,
                      lambda v: percent(v / 100)[:-2])
            else:
                _pair(score[1], 0.18 - 0.36 * k, model, before / 1000, after / 1000,
                      lambda v: f"{v:.1f}")

    for ax, rows in zip(share, (3, 1)):
        ax.set_xlim(0, 10.8)
        ax.set_ylim(-0.5, rows - 0.5)
        ax.set_xticks([0, 5, 10], ["0", "5", "10"] if rows == 1 else [])
        ax.spines["bottom"].set_visible(rows == 1)
        ax.tick_params(length=3 if rows == 1 else 0)
    share[1].set_xlabel("features kept (%)", labelpad=2)
    score[0].set_xlim(93, 100.2)
    score[0].set_ylim(-0.5, 2.5)
    score[0].set_xticks(range(93, 101))
    score[0].set_xlabel("validation accuracy (%), higher is better", labelpad=2)
    score[1].set_xlim(15.7, 18.9)
    score[1].set_ylim(-0.5, 0.5)
    score[1].set_xticks([16, 17, 18])
    score[1].set_xlabel("validation MAE (1000 USD), lower is better", labelpad=2)
    for ax in share + score:
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    for ax in score:
        ax.grid(axis="x")
    # Lines between the data sets lead from the names to the scores.
    for y in (upper[0] + step, upper[0] + 2 * step, upper[0] + 3 * step):
        fig.add_artist(style.line((0.0125, 0.985), (y, y), color=c.INACTIVE, lw=0.8))
    y = lower[0] + step + 0.002
    fig.add_artist(style.line((0.0125, 0.985), (y, y), color=c.INACTIVE, lw=0.8))

    head = upper[0] + 3 * step + 0.022
    style.panel_title(fig, left[0], head, "a", "Features kept")
    style.panel_title(fig, middle[0], head, "b", "Retrained models")
    ax = score[0]
    handles = [ax.plot([], [], "o", **ALL)[0], ax.plot([], [], "o", **KEPT)[0],
               ax.plot([], [], "o", ms=6, mfc=c.INK_SECONDARY, mec="none")[0],
               ax.plot([], [], "s", ms=6, mfc=c.INK_SECONDARY, mec="none")[0]]
    fig.legend(handles, ["all", "selected", "task network", "SVM / SVR"], ncol=4,
               loc="lower right", bbox_to_anchor=(0.992, head - 0.02), handletextpad=0.2,
               columnspacing=0.9, handlelength=1.2)
    style.heading(fig, "DNFS keeps 1 to 9 % of the features",
                  "Models retrained on all and on the selected features. One run per data set "
                  "(seed 0), so differences of about one point are not conclusive.")
    return save_figure(fig, "benchmarks", output)


def tradeoff(output=None):
    """Change of the score of the retrained task network against the share of features kept."""
    lam, delta = r"$\lambda$ = ", r"$\delta$ = "
    groups = [  # name, position of the name, marker, total, [(file, threshold, label, offset)]
        ("20 Newsgroups", (0.62, -4.45), "D", 20000, "accuracy", [
            ("basehock_lambda0.5", "0.01", lam + "0.5", (10, 0)),
            ("basehock_lambda2", "0.01", lam + "2", (0, 9)),
            ("basehock_lambda5", "0.01", lam + "5", (0, -9))]),
        ("MNIST, 3 vs. 8", (2.5, -2.2), "s", 784, "accuracy", [
            ("mnist38_lambda1.44", "0.01", lam + "1.44", (9, -2)),
            ("mnist38_lambda5", "0.01", lam + "5", (0, 9)),
            ("mnist38_lambda20", "0.01", lam + "20", (10, 0))]),
        ("MNIST, ten digits", (9.0, -1.65), "o", 784, "accuracy", [
            ("mnist_lambda10", "0.01", lam + "10", (-4, 9)),
            ("mnist_lambda3", "0.01", lam + "3", (10, 0)),
            ("mnist_lambda30", "0.01", lam + "30", (10, 0))]),
    ]
    ames = [("ames_lambda20", "0.1", delta + "0.1", (10, 0)),
            ("ames_lambda20", "0.05", delta + "0.05", (10, 0)),
            ("ames_lambda20", "0.01", delta + "0.01", (-10, -2))]
    fig = style.figure(3.95)
    left = fig.add_axes((0.075, 0.125, 0.555, 0.62))
    right = fig.add_axes((0.725, 0.125, 0.26, 0.62))

    def draw(ax, marker, total, metric, runs):
        scale = 100 if metric == "accuracy" else 1e-3
        points = []
        for file, threshold, label, offset in runs:
            summary = load_json(f"{file}_summary.json")
            entry = summary["thresholds"][threshold]
            change = scale * (entry[f"task_model_{metric}"]
                              - summary["all_features"][f"task_model_{metric}"])
            points.append((100 * entry["n_selected"] / total, change))
            dx, dy = offset
            ax.annotate(f"{entry['n_selected']} ({label})", points[-1], xytext=offset,
                        textcoords="offset points", fontsize=ty.NOTE,
                        ha="right" if dx < 0 else "center" if dx == 0 else "left",
                        va="center" if abs(dy) < 5 else "bottom" if dy > 0 else "top")
        points.sort()
        ax.plot(*zip(*points), color=c.INACTIVE, lw=1.6, zorder=2)
        ax.plot(*zip(*points), marker, ls="none", zorder=4, **KEPT)

    for name, (x, y), marker, total, metric, runs in groups:
        draw(left, marker, total, metric, runs)
        left.text(x, y, name, fontsize=ty.LABEL, fontweight="semibold", va="center")
    draw(right, "o", 276, "mae", ames)
    for ax, ticks, limits in [(left, [0.5, 1, 2, 5, 10, 20], (0.45, 26)),
                              (right, [0.5, 1, 2, 5, 10], (0.5, 14))]:
        ax.set_xscale("log")
        ax.set_xlim(*limits)
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.axhline(0, color=c.INK_SECONDARY, lw=1, ls=(0, (5, 3)), zorder=1)
        ax.grid(axis="y")
        ax.set_xlabel("features kept (%, log scale)")
    left.set_ylim(-5, 1)
    left.set_yticks(range(-5, 2), ["\N{MINUS SIGN}5", "\N{MINUS SIGN}4", "\N{MINUS SIGN}3",
                                    "\N{MINUS SIGN}2", "\N{MINUS SIGN}1", "0", "+1"])
    left.set_ylabel("change in accuracy (points)")
    left.annotate("all features", (0.45, 0), xytext=(4, 3), textcoords="offset points",
                  fontsize=ty.NOTE, color=c.INK_SECONDARY)
    right.set_ylim(-2, 8)
    right.set_yticks(range(-2, 9, 2), ["\N{MINUS SIGN}2", "0", "+2", "+4", "+6", "+8"])
    right.set_ylabel("change in MAE (1000 USD)", labelpad=2)
    right.annotate("all features", (14, 0), xytext=(0, 3), textcoords="offset points",
                   ha="right", fontsize=ty.NOTE, color=c.INK_SECONDARY)
    style.panel_label(left, "a", "Classification, higher is better")
    style.panel_label(right, "b", "Ames housing, lower is better")
    style.heading(fig, "Scores with subsets of different size, compared with all features",
                  "Task network retrained on each subset, compared with all features. One run per "
                  "point (seed 0). Labels: number of features and setting.")
    return save_figure(fig, "tradeoff", output)

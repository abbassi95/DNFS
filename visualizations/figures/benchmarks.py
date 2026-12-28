"""Scores with all and with the selected features on the benchmark data."""

from .. import colors as c
from .. import style
from .. import typography as ty
from ..data import load_json, percent, scores
from ..export import save_figure

DATASETS = [  # name, summary, metric, number of features
    ("MNIST, ten digits", "mnist_lambda10_summary.json", "accuracy", 784),
    ("MNIST, 3 against 8", "mnist38_lambda1.44_summary.json", "accuracy", 784),
    ("20 Newsgroups", "basehock_lambda2_summary.json", "accuracy", 20000),
    ("Ames housing", "ames_lambda20_summary.json", "mae", 276),
]
MARKERS = {"task network": "o", "SVM": "s"}


def _pair(ax, y, model, before, after, label):
    """Two connected markers with their values: hollow for all, amber for selected features."""
    ax.plot([before, after], [y, y], color=c.INACTIVE, lw=2.2, zorder=2)
    ax.plot(before, y, MARKERS[model], ms=7.5, mfc="white", mec=c.INK_SECONDARY, mew=1.5, zorder=3)
    ax.plot(after, y, MARKERS[model], ms=7.5, mfc=c.SELECTED, mec=c.INK, mew=0.8, zorder=4)
    low, high = min(before, after), max(before, after)
    for value, offset, ha in [(low, -8, "right"), (high, 8, "left")]:
        ax.annotate(label(value), (value, y), xytext=(offset, -0.5), textcoords="offset points",
                    ha=ha, va="center", fontsize=ty.NOTE,
                    color=c.INK if value == after else c.INK_SECONDARY)


def benchmarks(output=None):
    """Share of features kept, and accuracy or error before and after the selection."""
    fig = style.figure(4.9)
    top, bottom, rows = 0.735, 0.11, len(DATASETS)
    share = fig.add_axes((0.175, bottom, 0.27, top - bottom))
    step = (top - bottom) / rows
    accuracy = fig.add_axes((0.53, bottom + step + 0.085, 0.455, top - bottom - step - 0.085))
    error = fig.add_axes((0.53, bottom, 0.455, step - 0.035))

    for row, (name, file, metric, total) in enumerate(DATASETS):
        summary = load_json(file)
        kept = summary["n_selected"]
        y = rows - 1 - row
        share.barh(y, 100, height=0.26, color="#EEF2F6", zorder=1)
        share.barh(y, 100 * kept / total, height=0.26, color=c.SELECTED, zorder=2)
        share.text(0, y + 0.22, f"{kept} of {total:,}", fontsize=ty.LABEL, va="bottom")
        share.text(100, y + 0.22, f"{100 * (1 - kept / total):.1f} % removed", ha="right",
                   fontsize=ty.NOTE, va="bottom", color=c.INK_SECONDARY)
        share.text(-6, y, name, ha="right", va="center", fontsize=ty.LABEL)
        for k, (model, (before, after)) in enumerate(scores(summary, metric).items()):
            if metric == "accuracy":
                _pair(accuracy, 2 - row + 0.17 - 0.34 * k, model, 100 * before, 100 * after,
                      lambda v: percent(v / 100)[:-2])
            else:
                _pair(error, 0.17 - 0.34 * k, model, before / 1000, after / 1000,
                      lambda v: f"{v:.1f}")

    share.set_ylim(-0.5, rows - 0.5)
    share.set_xlim(0, 100)
    share.set_xticks([0, 50, 100])
    share.set_yticks([])
    share.spines["left"].set_visible(False)
    share.set_xlabel("features kept (%)")
    accuracy.set_ylim(-0.45, 2.45)
    accuracy.set_xlim(90, 100.9)
    accuracy.set_xticks(range(90, 101, 2))
    accuracy.set_xlabel("validation accuracy (%), axis starts at 90", labelpad=2)
    error.set_ylim(-0.45, 0.45)
    error.set_xlim(14.9, 20.35)
    error.set_xticks(range(15, 21))
    error.set_xlabel("validation MAE (1000 $), lower is better", labelpad=2)
    for ax in (accuracy, error):
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
    for x, label in [(0.0125, "a"), (0.53, "b")]:
        fig.text(x, 0.79, label, fontsize=ty.TITLE, fontweight="semibold")
    fig.text(0.035, 0.79, "Features kept", fontsize=ty.TITLE - 0.8)
    fig.text(0.55, 0.79, "Retrained models", fontsize=ty.TITLE - 0.8)
    handles = [
        accuracy.plot([], [], "o", ms=7, mfc="white", mec=c.INK_SECONDARY, mew=1.5)[0],
        accuracy.plot([], [], "o", ms=7, mfc=c.SELECTED, mec=c.INK, mew=0.8)[0],
        accuracy.plot([], [], "o", ms=6, mfc=c.INK_SECONDARY, mec="none")[0],
        accuracy.plot([], [], "s", ms=6, mfc=c.INK_SECONDARY, mec="none")[0]]
    fig.legend(handles, ["all features", "selected", "task network", "SVM / SVR"], ncol=4,
               loc="upper left", bbox_to_anchor=(0.522, 0.905), handletextpad=0.3,
               columnspacing=1.1, handlelength=1.2)
    style.heading(fig, "Validation scores with all and with the selected features",
                  "Models retrained on all and on the selected features. One run per data set "
                  "(seed 0), so differences of about one point are not conclusive.")
    return save_figure(fig, "benchmarks", output)


def tradeoff(output=None):
    """Score of the retrained task network against the number of features."""
    lam, delta = r"$\lambda$ = ", r"$\delta$ = "
    # Label positions: (horizontal and vertical offset in points, alignment)
    left, right = (-9, 0, "right", "center"), (9, 0, "left", "center")
    above, under = (0, 13, "center", "bottom"), (0, -9, "center", "top")
    panels = [
        ("MNIST, ten digits", [(lam + v, f"mnist_lambda{v}_summary.json", "0.01")
                               for v in ("10", "3", "30")], "accuracy", 784,
         [left, (7, -8, "left", "center"), above]),
        ("MNIST, 3 against 8", [(lam + v, f"mnist38_lambda{v}_summary.json", "0.01")
                                for v in ("1.44", "5", "20")], "accuracy", 784,
         [under, (-9, 6, "right", "center"), right]),
        ("20 Newsgroups", [(lam + v, f"basehock_lambda{v}_summary.json", "0.01")
                           for v in ("0.5", "2", "5")], "accuracy", 20000,
         [right, left, right]),
        ("Ames housing", [(delta + v, "ames_lambda20_summary.json", v)
                          for v in ("0.1", "0.05", "0.01")], "mae", 276,
         [right, right, under]),
    ]
    fig = style.figure(5.6)
    axes = fig.subplots(2, 2, gridspec_kw=dict(left=0.075, right=0.985, top=0.82, bottom=0.095,
                                               hspace=0.55, wspace=0.19))
    for ax, (name, runs, metric, total, places), letter in zip(axes.flat, panels, "abcd"):
        scale = 100 if metric == "accuracy" else 1e-3
        points = []
        for label, file, threshold in runs:
            summary = load_json(file)
            entry = summary["thresholds"][threshold]
            points.append((entry["n_selected"], scale * entry[f"task_model_{metric}"], label))
        full = scale * summary["all_features"][f"task_model_{metric}"]
        ax.axhline(full, color=c.INK_SECONDARY, lw=1, ls=(0, (5, 3)), zorder=1)
        ax.plot(total, full, "o", ms=8, mfc="white", mec=c.INK_SECONDARY, mew=1.5, zorder=4)
        ax.annotate(f"all {total:,}", (total, full), xytext=(0, -9), ha="center", va="top",
                    textcoords="offset points", fontsize=ty.NOTE, color=c.INK_SECONDARY)
        for (n, score, label), (dx, dy, ha, va) in zip(points, places):
            ax.plot(n, score, "o", ms=8, mfc=c.SELECTED, mec=c.INK, mew=0.8, zorder=5)
            ax.annotate(f"{n} ({label})", (n, score), xytext=(dx, dy), ha=ha, va=va,
                        textcoords="offset points", fontsize=ty.NOTE)
        ax.set_xscale("log")
        ticks = {784: [10, 30, 100, 300, 784], 20000: [100, 1000, 20000],
                 276: [2, 5, 20, 100, 276]}[total]
        ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
        ax.minorticks_off()
        ax.set_xlim({784: 7, 20000: 30, 276: 1.5}[total], total * 1.6)
        if metric == "accuracy":
            ax.set_ylim(90, 100.4)
            ax.set_yticks(range(90, 101, 2))
            ax.set_ylabel("accuracy (%)")
        else:
            ax.set_ylim(0, 28)
            ax.set_yticks(range(0, 26, 5))
            ax.set_ylabel("MAE (1000 $)")
        ax.grid(axis="y")
        ax.set_xlabel("number of features (log scale)")
        style.panel_label(ax, letter, name + (", lower is better" if metric == "mae" else ""))
    style.heading(fig, "Validation score against the number of features",
                  "Task network retrained on each subset, one run per point (seed 0). Dashed: "
                  "score with all features. The accuracy axes start at 90 %.")
    return save_figure(fig, "tradeoff", output)


"""Parameter sweep on the synthetic datasets.

``run`` trains DNFS for every combination of task, lambda and seed and stores
the mask history. ``analyze`` applies the selection rule of Section 6.5 to the
stored masks for a grid of thresholds delta and fractions p, which needs no
retraining, and reports the share of valid and optimal subsets.

Examples:
    python experiments/sweep_synthetic.py run --tasks reg cls --lambdas 1 2 5 --seeds 0 1 2
    python experiments/sweep_synthetic.py analyze
"""

import argparse
import itertools
from pathlib import Path

from common import REPO_ROOT

import numpy as np

TASKS = {
    "reg": ("regression", False),
    "cls": ("classification", False),
    "reg-nl": ("regression", True),
    "cls-nl": ("classification", True),
}
DEFAULT_DIR = REPO_ROOT / "results" / "sweep"


def run(args):
    import tensorflow as tf
    from tensorflow.keras.utils import to_categorical

    from dnfs import FeatureSelector, generate_data
    from dnfs.synthetic import FEATURES
    from synthetic import SELECTOR_NODES, SIZE, TASK_NODES, TRAIN_FRACTION

    if args.threads:
        tf.config.threading.set_intra_op_parallelism_threads(args.threads)
        tf.config.threading.set_inter_op_parallelism_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)

    for task, lam, seed in itertools.product(args.tasks, args.lambdas, args.seeds):
        path = args.output / f"{task}_lam{lam:g}_seed{seed}.npz"
        if path.exists():
            continue
        kind, nonlinear = TASKS[task]
        regression = kind == "regression"
        df = generate_data(linear=not nonlinear, classification=not regression, size=SIZE)
        X = df[FEATURES].to_numpy(np.float32)
        y = df["y"].to_numpy(np.float32) if regression else to_categorical(df["y"].to_numpy())
        if regression and args.normalize_target:
            y = (y - y.min()) / (y.max() - y.min())
        n = int(TRAIN_FRACTION * SIZE)

        tf.keras.utils.set_random_seed(seed)
        selector = FeatureSelector(SELECTOR_NODES, TASK_NODES[kind],
                                   task_activation=args.task_activation)
        selector.compile(factor_loss=lam, regression=regression,
                         loss="mse" if regression else "categorical_crossentropy",
                         metric="mae" if regression else "categorical_accuracy")
        history = selector.fit(args.epochs, X[:n], y[:n], validation_data=(X[n:], y[n:]),
                               verbose=0)
        np.savez(path, epochs_run=selector.epochs_run, **history)
        print(f"{path.name}: done", flush=True)


def analyze(args):
    from dnfs import select_features
    from dnfs.synthetic import is_optimal, is_valid

    runs = {}
    for path in sorted(args.output.glob("*.npz")):
        task, lam, _seed = path.stem.split("_")
        data = np.load(path)
        runs.setdefault((task, float(lam[3:])), []).append(
            (data["masks"], int(data["epochs_run"])))

    rows = []
    for (task, lam), masks in sorted(runs.items()):
        for delta, p in itertools.product(args.deltas, args.ps):
            subsets = [select_features(m, e, threshold=delta, p=p) for m, e in masks]
            rows.append({
                "task": task, "lambda": lam, "delta": delta, "p": p, "runs": len(subsets),
                "valid": np.mean([is_valid(s) for s in subsets]),
                "optimal": np.mean([is_optimal(s) for s in subsets]),
                "size": np.mean([len(s) for s in subsets]),
                "size_std": np.std([len(s) for s in subsets]),
            })

    header = f"{'task':7} {'lambda':>6} {'delta':>6} {'p':>5} {'runs':>4} " \
             f"{'valid':>6} {'optimal':>7} {'size':>11}"
    for task in [t for t in TASKS if any(r["task"] == t for r in rows)]:
        task_rows = [r for r in rows if r["task"] == task]
        task_rows.sort(key=lambda r: (-r["optimal"], -r["valid"], r["size_std"]))
        print(f"\nBest settings for {task}:\n{header}")
        for r in task_rows[:args.top]:
            print(f"{r['task']:7} {r['lambda']:6g} {r['delta']:6g} {r['p']:5g} {r['runs']:4d} "
                  f"{r['valid']:6.0%} {r['optimal']:7.0%} "
                  f"{r['size']:5.2f} +- {r['size_std']:.2f}")

    if args.csv:
        import csv
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    p_run.add_argument("--lambdas", nargs="+", type=float, default=[0.5, 1, 2, 3, 5, 10, 20])
    p_run.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p_run.add_argument("--epochs", type=int, default=400)
    p_run.add_argument("--task-activation", default="sigmoid")
    p_run.add_argument("--normalize-target", action="store_true",
                       help="min-max scale the regression target (assumed by Eq. 7)")
    p_run.add_argument("--threads", type=int, default=0, help="TensorFlow threads, 0 = all")
    p_run.add_argument("--output", type=Path, default=DEFAULT_DIR)

    p_an = sub.add_parser("analyze")
    p_an.add_argument("--deltas", nargs="+", type=float,
                      default=[0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
    p_an.add_argument("--ps", nargs="+", type=float, default=[0.5, 0.75, 0.9])
    p_an.add_argument("--top", type=int, default=8)
    p_an.add_argument("--csv", type=Path, default=None)
    p_an.add_argument("--output", type=Path, default=DEFAULT_DIR)

    args = parser.parse_args()
    run(args) if args.command == "run" else analyze(args)


if __name__ == "__main__":
    main()

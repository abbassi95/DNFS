"""Helpers shared by the experiment scripts."""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import tensorflow as tf


def base_parser(description, epochs, factor_loss, batch_size):
    """Argument parser with the options every experiment has.

    The defaults passed in are the values of Table E.7.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--epochs", type=int, default=epochs)
    parser.add_argument("--factor-loss", type=float, default=factor_loss,
                        help="lambda in Eq. (2)")
    parser.add_argument("--batch-size", type=int, default=batch_size)
    parser.add_argument("--threshold", type=float, default=0.01,
                        help="delta in Section 6.5")
    parser.add_argument("--compare-thresholds", type=float, nargs="+", default=[],
                        help="also report the selection for these values of delta "
                             "(from the same training run)")
    parser.add_argument("--p", type=float, default=0.75,
                        help="fraction of epochs a feature must be selected in")
    parser.add_argument("--early-stopping", type=int, nargs=2, metavar=("PATIENCE", "WINDOW"),
                        help="enable early stopping on the validation metric")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--evaluate", action="store_true",
                        help="retrain a task network and an SVM on all and on the selected features")
    parser.add_argument("--eval-epochs", type=int, default=100,
                        help="epochs for retraining the task network with --evaluate")
    parser.add_argument("--output", type=Path, default=None,
                        help="directory for history.npz and summary.json")
    parser.add_argument("--verbose", type=int, default=2, choices=[0, 1, 2])
    return parser


def set_seed(seed):
    """Seed Python, NumPy and TensorFlow."""
    tf.keras.utils.set_random_seed(seed)


def run_selection(selector, args, X_train, y_train, X_val, y_val, regression):
    """Compile and fit the selector with the parsed options; return (history, selected)."""
    selector.compile(
        factor_loss=args.factor_loss,
        regression=regression,
        loss="mse" if regression else "categorical_crossentropy",
        metric="mae" if regression else "categorical_accuracy",
        threshold=args.threshold,
        early_stopping=tuple(args.early_stopping) if args.early_stopping else None,
        verbose=args.verbose,
    )
    history = selector.fit(args.epochs, X_train, y_train, batch_size=args.batch_size,
                           validation_data=(X_val, y_val), verbose=args.verbose)
    selected = selector.eval(p=args.p)
    return history, selected


def compare_thresholds(selector, args, score=None):
    """Selection (and optionally scores) for --threshold and --compare-thresholds.

    ``score`` maps an array of feature indices to a dict of metrics; it is
    only called with --evaluate. Returns {delta: {...}}.
    """
    from dnfs import select_features

    results = {}
    for delta in dict.fromkeys([args.threshold] + list(args.compare_thresholds)):
        selected = select_features(selector.masks, selector.epochs_run, delta, p=args.p)
        entry = {"n_selected": len(selected), "selected": selected.tolist()}
        if score is not None and args.evaluate and len(selected) > 0:
            entry.update(score(selected))
        results[delta] = entry
        metrics = {k: v for k, v in entry.items() if k != "selected"}
        print(f"delta = {delta:g}: {metrics}")
    return results


def save_results(output, history, summary):
    """Write the training history and a JSON summary to ``output``."""
    if output is None:
        return
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / "history.npz", **history)
    with open(output / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(f"Results written to {output}")

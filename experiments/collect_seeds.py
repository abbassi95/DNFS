"""Collect runs of experiments/mnist.py with different seeds in one file for the figures.

Example (after ten runs with --seed 0 ... 9 --evaluate --output results/mnist38/seed0 ...):
    python experiments/collect_seeds.py results/mnist38 docs/data/mnist38_lambda1.44_seeds0-9.npz
"""

import argparse
import json
from pathlib import Path

import numpy as np

HISTORY = ["num", "loss_task", "loss_selection", "penalization", "val_metric"]
SCORES = ["task_model_accuracy", "svm_accuracy"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="folder with one subfolder per seed")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    folders = sorted(args.folder.glob("seed*"), key=lambda p: int(p.name[4:]))
    arrays = {"seeds": [int(p.name[4:]) for p in folders], "selected": []}
    for folder in folders:
        summary = json.loads((folder / "summary.json").read_text())
        chosen = summary["thresholds"][str(summary["args"]["threshold"])]
        pixels = np.zeros(784, dtype=bool)
        pixels[chosen["selected"]] = True
        arrays["selected"].append(pixels)
        for name in SCORES:
            arrays.setdefault(f"all_{name}", []).append(summary["all_features"][name])
            arrays.setdefault(f"selected_{name}", []).append(chosen[name])
        with np.load(folder / "history.npz") as history:
            for name in HISTORY:
                arrays.setdefault(f"history_{name}", []).append(
                    history[name].astype(np.float32))
        factor = summary["args"]["factor_loss"]
    np.savez_compressed(args.output, factor_loss=factor, **arrays)
    print(f"wrote {args.output}: {len(folders)} runs, "
          f"{np.sum(arrays['selected'], axis=1)} selected pixels")


if __name__ == "__main__":
    main()

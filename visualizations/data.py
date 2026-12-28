"""Loading of the stored results in docs/data. Needs neither TensorFlow nor training."""

import csv
import json
from dataclasses import dataclass

import numpy as np

from .export import ROOT

DATA = ROOT / "docs" / "data"
FEATURES = [f"$x_{i}$" for i in range(10)]
SEEDS = list(range(15, 25))
EXAMPLE = 2  # the figures show the third test image of every digit


@dataclass(frozen=True)
class Task:
    """A synthetic task with the default lambda and delta of experiments/synthetic.py."""

    key: str
    title: str
    factor: float
    threshold: float


TASKS = [
    Task("reg", "Regression, linear", 20, 0.2),
    Task("cls", "Classification, linear", 10, 0.2),
    Task("reg-nl", "Regression, non-linear", 20, 0.2),
    Task("cls-nl", "Classification, non-linear", 1, 0.02),
]
PAIRS = [(0, 7), (1, 8), (2, 5), (3, 6)]
NOISE = [4, 9]


def select_features(masks, threshold, p=0.75):
    """Selection rule of Section 6.5, the same as dnfs.select_features."""
    epochs = masks.shape[1]
    start = int((epochs - 1) * 0.5)
    counts = np.sum(masks[:, start:] > threshold, axis=1)
    return np.flatnonzero(counts > int(p * (epochs - start)))


def load_npz(name):
    """Return the arrays of a file in docs/data as a dict; float16 becomes float64."""
    with np.load(DATA / name) as data:
        return {k: data[k].astype(float) if data[k].dtype == np.float16 else data[k]
                for k in data}


def load_json(name):
    with open(DATA / name, encoding="utf-8") as f:
        return json.load(f)


def load_csv(name):
    """Return the rows of a CSV file as dicts, numbers converted to float."""
    def number(text):
        try:
            return float(text)
        except ValueError:
            return text

    with open(DATA / name, encoding="utf-8", newline="") as f:
        return [{k: number(v) for k, v in row.items()} for row in csv.DictReader(f)]


def scores(summary, metric):
    """Scores of the task network and the SVM on all and on the selected features."""
    selected = summary["thresholds"]["0.01"]
    return {model: (summary["all_features"][f"{key}_{metric}"], selected[f"{key}_{metric}"])
            for model, key in [("task network", "task_model"), ("SVM", "svm")]}


def percent(value, digits=1):
    """Format a share as percent, rounding half up (0.9525 gives 95.3)."""
    scale = 10 ** digits
    scaled = round(100 * scale * round(float(value), 6), 6)
    return f"{np.floor(scaled + 0.5) / scale:.{digits}f} %"

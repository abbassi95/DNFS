"""DNFS on MNIST (Table 2, Fig. 4).

Examples:
    python experiments/mnist.py --evaluate --output results/mnist
    python experiments/mnist.py --digits 3 8 --factor-loss 1.44 --output results/mnist38
"""

from common import base_parser, compare_thresholds, run_selection, save_results, set_seed

import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras.utils import to_categorical

from dnfs import FeatureSelector
from dnfs.evaluation import svm_score, task_model_score

# Tables E.7, E.8 and H.10.
SELECTOR_NODES = [784, 256, 784]
TASK_NODES = [784, 242, 100]  # followed by one output per class


def main():
    parser = base_parser(__doc__.splitlines()[0], epochs=300, factor_loss=10.0, batch_size=64)
    parser.add_argument("--n-samples", type=int, default=10000,
                        help="random subset of the 70000 MNIST images (of the chosen digits)")
    parser.add_argument("--digits", type=int, nargs="+", default=None,
                        help="use only these digits, for example --digits 3 8")
    args = parser.parse_args()
    set_seed(args.seed)

    # All 70000 images (Keras keeps a copy in ~/.keras/datasets).
    (x_a, y_a), (x_b, y_b) = keras.datasets.mnist.load_data()
    images = np.concatenate([x_a, x_b]).reshape(-1, 784)
    targets = np.concatenate([y_a, y_b])
    digits = sorted(args.digits) if args.digits else list(range(10))
    keep = np.flatnonzero(np.isin(targets, digits))
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(keep, min(args.n_samples, len(keep)), replace=False)
    X = images[idx].astype(np.float32) / 255.0
    labels = np.searchsorted(digits, targets[idx])  # class k is digits[k]
    n_classes = len(digits)
    task_nodes = TASK_NODES + [n_classes]

    X_train, X_val, l_train, l_val = train_test_split(X, labels, test_size=0.2,
                                                      random_state=42)
    y_train, y_val = to_categorical(l_train, n_classes), to_categorical(l_val, n_classes)

    selector = FeatureSelector(selector_nodes=SELECTOR_NODES, task_nodes=task_nodes,
                               task_activation="softmax")
    history, selected = run_selection(selector, args, X_train, y_train, X_val, y_val,
                                      regression=False)
    print(f"Selected {len(selected)} of 784 pixels: {selected.tolist()}")
    summary = {"args": vars(args), "selected": selected.tolist(),
               "n_selected": len(selected)}

    def score(features):
        return {
            "task_model_accuracy": task_model_score(
                task_nodes, X_train, y_train, X_val, y_val, features,
                task_activation="softmax", regression=False,
                epochs=args.eval_epochs, batch_size=args.batch_size),
            "svm_accuracy": svm_score(X_train, l_train, X_val, l_val, features,
                                      regression=False),
        }

    if args.evaluate:
        summary["all_features"] = score(None)
        print(f"All features: {summary['all_features']}")
    summary["thresholds"] = compare_thresholds(selector, args, score)

    save_results(args.output, history, summary)


if __name__ == "__main__":
    main()

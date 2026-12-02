"""DNFS on MNIST (Table 2, Fig. 4).

Example:
    python experiments/mnist.py --evaluate --output results/mnist
"""

from common import base_parser, run_selection, save_results, set_seed

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

from dnfs import FeatureSelector
from dnfs.evaluation import svm_score, task_model_score

# Tables E.7, E.8 and H.10.
SELECTOR_NODES = [784, 256, 784]
TASK_NODES = [784, 242, 100, 10]


def main():
    parser = base_parser(__doc__.splitlines()[0], epochs=300, factor_loss=10.0, batch_size=64)
    parser.add_argument("--n-samples", type=int, default=10000,
                        help="random subset of the 70000 MNIST images")
    parser.add_argument("--data-dir", default=None, help="scikit-learn data cache")
    args = parser.parse_args()
    set_seed(args.seed)

    # The liac-arff parser avoids a failure of the pandas parser with pandas 3.
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff",
                         data_home=args.data_dir)
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(mnist.target), args.n_samples, replace=False)
    X = mnist.data[idx].astype(np.float32) / 255.0
    labels = mnist.target[idx].astype(int)

    X_train, X_val, l_train, l_val = train_test_split(X, labels, test_size=0.2,
                                                      random_state=42)
    y_train, y_val = to_categorical(l_train, 10), to_categorical(l_val, 10)

    selector = FeatureSelector(selector_nodes=SELECTOR_NODES, task_nodes=TASK_NODES,
                               task_activation="softmax")
    history, selected = run_selection(selector, args, X_train, y_train, X_val, y_val,
                                      regression=False)
    print(f"Selected {len(selected)} of 784 pixels: {selected.tolist()}")
    summary = {"args": vars(args), "selected": selected.tolist(),
               "n_selected": len(selected)}

    if args.evaluate and len(selected) > 0:
        for name, features in [("all", None), ("selected", selected)]:
            summary[f"task_model_accuracy_{name}"] = task_model_score(
                TASK_NODES, X_train, y_train, X_val, y_val, features,
                task_activation="softmax", regression=False,
                epochs=args.eval_epochs, batch_size=args.batch_size)
            summary[f"svm_accuracy_{name}"] = svm_score(X_train, l_train, X_val, l_val,
                                                        features, regression=False)
        print({k: v for k, v in summary.items() if "accuracy" in k})

    save_results(args.output, history, summary)


if __name__ == "__main__":
    main()

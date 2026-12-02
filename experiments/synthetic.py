"""DNFS on the synthetic datasets (Section 4.1, Table 1).

Examples:
    python experiments/synthetic.py --task regression
    python experiments/synthetic.py --task classification --nonlinear
    python experiments/synthetic.py --task regression --trials 10
    python experiments/synthetic.py --task regression --settings paper
"""

from common import base_parser, run_selection, save_results, set_seed

import numpy as np
from tensorflow.keras.utils import to_categorical

from dnfs import FeatureSelector, generate_data
from dnfs.evaluation import svm_score, task_model_score
from dnfs.synthetic import FEATURES, is_optimal, is_valid

# Table E.8. The architecture is the same for linear and non-linear data.
SELECTOR_NODES = [10, 100, 75, 50, 10]
TASK_NODES = {
    "regression": [10, 20, 100, 50, 50, 25, 1],
    "classification": [10, 20, 60, 30, 20, 10, 2],
}
# (lambda, delta) per task, keyed by (task, nonlinear).
# "paper": Table E.7, as used in version 1.0.
# "tuned": chosen in version 1.1 with experiments/sweep_synthetic.py; on ten
# seeds not used for the choice they give optimal subsets in 90 to 100 % of
# the runs (see README).
SETTINGS = {
    "paper": {
        ("regression", False): (2.0, 0.01),
        ("classification", False): (3.0, 0.01),
        ("regression", True): (2.0, 0.01),
        ("classification", True): (3.0, 0.01),
    },
    "tuned": {
        ("regression", False): (20.0, 0.2),
        ("classification", False): (10.0, 0.2),
        ("regression", True): (20.0, 0.2),
        ("classification", True): (1.0, 0.02),
    },
}

# Appendix E.3 states a linear (regression) or softmax (classification) output
# layer, but the original scripts used sigmoid for both. With sigmoid the
# selection matches Table 1 (optimal in 3 of 3 seeds for linear regression),
# with a linear output it was optimal in 1 of 3, so sigmoid is the default.
# With an unscaled target the sigmoid output cannot fit y (validation MAE about
# 1.8, close to predicting the mean), although the selection works. With a
# min-max scaled target the task network fits (MAE about 0.16 to 0.30 in units
# of y) and lambda = 200, delta = 0.01 gave 100 % (linear) and 70 % (non-linear)
# optimal subsets on seeds 15 to 24.
SCALED_TARGET_SETTINGS = (200.0, 0.01)
SIZE = 1500
TRAIN_FRACTION = 2 / 3


def main():
    parser = base_parser(__doc__.splitlines()[0], epochs=400, factor_loss=None, batch_size=32)
    parser.set_defaults(threshold=None)
    parser.add_argument("--task", choices=["regression", "classification"], default="regression")
    parser.add_argument("--nonlinear", action="store_true", help="use Eq. (4) instead of Eq. (3)")
    parser.add_argument("--data-seed", type=int, default=40, help="seed of the data generator")
    parser.add_argument("--trials", type=int, default=1,
                        help="repeat the selection with seeds seed, seed+1, ...")
    parser.add_argument("--scale-target", action="store_true",
                        help="min-max scale the regression target so the task network can fit "
                             "it (tuned default then lambda = 200, delta = 0.01)")
    parser.add_argument("--settings", choices=list(SETTINGS), default="tuned",
                        help="default lambda and delta; --factor-loss and --threshold override")
    parser.add_argument("--task-activation", default="sigmoid",
                        help="output activation of the task network")
    args = parser.parse_args()

    regression = args.task == "regression"
    lam, delta = SETTINGS[args.settings][(args.task, args.nonlinear)]
    if args.scale_target and regression and args.settings == "tuned":
        lam, delta = SCALED_TARGET_SETTINGS
    if args.factor_loss is None:
        args.factor_loss = lam
    if args.threshold is None:
        args.threshold = delta
    activation = args.task_activation

    df = generate_data(linear=not args.nonlinear, classification=not regression,
                       size=SIZE, seed=args.data_seed)
    X = df[FEATURES].to_numpy(dtype=np.float32)
    y = df["y"].to_numpy(dtype=np.float32) if regression else to_categorical(df["y"].to_numpy())
    if regression and args.scale_target:
        y = (y - y.min()) / (y.max() - y.min())
    n_train = int(TRAIN_FRACTION * SIZE)
    X_train, X_val, y_train, y_val = X[:n_train], X[n_train:], y[:n_train], y[n_train:]

    trials = []
    for trial in range(args.trials):
        seed = args.seed + trial
        set_seed(seed)
        selector = FeatureSelector(selector_nodes=SELECTOR_NODES,
                                   task_nodes=TASK_NODES[args.task],
                                   task_activation=activation)
        history, selected = run_selection(selector, args, X_train, y_train, X_val, y_val,
                                          regression)
        names = [FEATURES[i] for i in selected]
        result = {"seed": seed, "selected": selected.tolist(), "names": names,
                  "valid": is_valid(selected), "optimal": is_optimal(selected)}
        print(f"Trial {trial + 1}, seed {seed}: selected {names} "
              f"(valid: {result['valid']}, optimal: {result['optimal']})")

        if args.evaluate and len(selected) > 0:
            labels_train = y_train if regression else y_train.argmax(axis=1)
            labels_val = y_val if regression else y_val.argmax(axis=1)
            for name, features in [("all", None), ("selected", selected)]:
                result[f"task_model_{name}"] = task_model_score(
                    TASK_NODES[args.task], X_train, y_train, X_val, y_val, features,
                    task_activation=activation, regression=regression,
                    epochs=args.eval_epochs, batch_size=args.batch_size)
                result[f"svm_{name}"] = svm_score(X_train, labels_train, X_val, labels_val,
                                                  features, regression=regression)
            print({k: v for k, v in result.items() if k.startswith(("task_model", "svm"))})

        trials.append(result)
        if args.output is not None:
            save_results(args.output / f"seed{seed}", history, {"args": vars(args), **result})

    if args.trials > 1:
        sizes = [len(t["selected"]) for t in trials]
        print(f"{args.trials} trials: valid {np.mean([t['valid'] for t in trials]):.0%}, "
              f"optimal {np.mean([t['optimal'] for t in trials]):.0%}, "
              f"subset size {np.mean(sizes):.2f} +- {np.std(sizes):.2f}")


if __name__ == "__main__":
    main()

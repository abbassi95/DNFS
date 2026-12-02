"""DNFS on the Ames housing data (Table 2, Fig. 4).

Example:
    python experiments/ames.py --evaluate --output results/ames
"""

from common import (REPO_ROOT, base_parser, compare_thresholds, run_selection, save_results,
                    set_seed)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from dnfs import FeatureSelector
from dnfs.evaluation import svm_score, task_model_score

# Table E.8. The input size is the number of columns after one-hot encoding.
SELECTOR_HIDDEN = [256]
TASK_HIDDEN = [128, 64, 32]

# Table E.7 lists lambda = 1e-9 for Ames, which does not fit lambda_calc = 20
# from Eq. (7). The original script used 20, which is kept here.
FACTOR_LOSS = 20.0


def load_ames(path):
    """Return one-hot encoded features, the min-max scaled target and (y_min, y_max)."""
    df = pd.read_csv(path)
    # Missing values become 0 in every column, as in the original script. Text
    # columns are cast to object first because pandas 3 refuses to put 0 into
    # its string dtype; with pandas 2 this changes nothing.
    text_columns = df.select_dtypes(exclude="number").columns
    df = df.astype({c: object for c in text_columns}).fillna(0)
    X = pd.get_dummies(df.drop(columns=["SalePrice", "PID", "Order"]), drop_first=True)
    y = df["SalePrice"].astype(float)
    y_min, y_max = y.min(), y.max()
    return X.astype(float), (y - y_min) / (y_max - y_min), (y_min, y_max)


def main():
    parser = base_parser(__doc__.splitlines()[0], epochs=600, factor_loss=FACTOR_LOSS,
                         batch_size=32)
    parser.add_argument("--data", default=str(REPO_ROOT / "data" / "AmesHousing.csv"))
    args = parser.parse_args()
    set_seed(args.seed)

    X, y, (y_min, y_max) = load_ames(args.data)
    feature_names = list(X.columns)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    y_train, y_val = y_train.to_numpy(), y_val.to_numpy()
    n = X_train.shape[1]
    print(f"{n} features after one-hot encoding (276 in the paper)")

    # The target is min-max scaled, so the task network ends with ReLU (Appendix E.3).
    task_nodes = [n] + TASK_HIDDEN + [1]
    selector = FeatureSelector(selector_nodes=[n] + SELECTOR_HIDDEN + [n],
                               task_nodes=task_nodes, task_activation="relu")
    history, selected = run_selection(selector, args, X_train, y_train, X_val, y_val,
                                      regression=True)
    scale = y_max - y_min
    names = [feature_names[i] for i in selected]
    print(f"Selected {len(selected)} of {n} features: {names}")
    print(f"Validation MAE of the task network in the last epoch: "
          f"{history['val_metric'][selector.last_epoch] * scale:.0f} $")
    summary = {"args": vars(args), "selected": selected.tolist(), "names": names,
               "n_selected": len(selected)}

    def score(features):
        return {
            "task_model_mae": scale * task_model_score(
                task_nodes, X_train, y_train, X_val, y_val, features,
                task_activation="relu", regression=True,
                epochs=args.eval_epochs, batch_size=args.batch_size),
            "svm_mae": scale * svm_score(X_train, y_train, X_val, y_val, features,
                                         regression=True),
        }

    if args.evaluate:
        summary["all_features"] = score(None)
        print(f"All features: {summary['all_features']}")
    summary["thresholds"] = compare_thresholds(selector, args, score)

    save_results(args.output, history, summary)


if __name__ == "__main__":
    main()

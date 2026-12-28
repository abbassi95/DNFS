"""Record single training steps of a synthetic run, for the method animation.

Trains DNFS exactly like experiments/synthetic.py and keeps the weights of both networks after
every epoch. After training, the forward pass of one batch is repeated with each set of
weights: shuffle, sample-level mask (dropout active, as in training), masked batch, prediction
and losses. The training run itself is not changed by the recording.

Examples:
    python experiments/record_step.py --task classification --seed 15 --output results/step_cls
"""

import argparse
from pathlib import Path

from common import set_seed

import numpy as np
from tensorflow.keras.utils import to_categorical

from dnfs import FeatureSelector, generate_data
from dnfs.synthetic import FEATURES, is_optimal
from synthetic import SELECTOR_NODES, SETTINGS, SIZE, TASK_NODES, TRAIN_FRACTION

ROWS_SHOWN = 6


class RecordingSelector(FeatureSelector):
    """FeatureSelector that copies the weights of both networks after every epoch."""

    def _should_stop(self, epoch):
        self.snapshots.append((self.selection_model.get_weights(), self.model.get_weights()))
        return super()._should_stop(epoch)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", choices=["regression", "classification"],
                        default="classification")
    parser.add_argument("--nonlinear", action="store_true")
    parser.add_argument("--seed", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True, help="path of the .npz file")
    args = parser.parse_args()

    regression = args.task == "regression"
    lam, delta = SETTINGS[(args.task, args.nonlinear)]
    df = generate_data(linear=not args.nonlinear, classification=not regression, size=SIZE)
    X = df[FEATURES].to_numpy(np.float32)
    y = df["y"].to_numpy(np.float32) if regression else to_categorical(df["y"].to_numpy())
    n = int(TRAIN_FRACTION * SIZE)

    set_seed(args.seed)
    selector = RecordingSelector(SELECTOR_NODES, TASK_NODES[args.task],
                                 task_activation="sigmoid")
    selector.snapshots = []
    selector.compile(factor_loss=lam, regression=regression,
                     loss="mse" if regression else "categorical_crossentropy",
                     metric="mae" if regression else "categorical_accuracy", threshold=delta)
    history = selector.fit(args.epochs, X[:n], y[:n], batch_size=args.batch_size,
                           validation_data=(X[n:], y[n:]), verbose=0)
    selected = selector.eval()
    print(f"selected {[FEATURES[i] for i in selected]}, optimal: {is_optimal(selected)}")

    # The same batch and the same new row order are used at every recorded epoch. The rows
    # shown in the animation are shuffled among themselves and none keeps its place, so that
    # each can be followed. In training the order is random and a row can keep its place.
    rng = np.random.default_rng(args.seed)
    rows = rng.choice(n, args.batch_size, replace=False)
    shown = np.arange(ROWS_SHOWN)
    while np.any(shown == np.arange(ROWS_SHOWN)):
        shown = rng.permutation(ROWS_SHOWN)
    permutation = np.concatenate([shown,
                                  ROWS_SHOWN + rng.permutation(args.batch_size - ROWS_SHOWN)])
    x, target = X[rows], y[rows].reshape(args.batch_size, -1)
    steps = {"mask": [], "prediction": [], "loss_task": [], "penalization": []}
    for weights_selection, weights_task in selector.snapshots:
        selector.selection_model.set_weights(weights_selection)
        selector.model.set_weights(weights_task)
        mask = selector.selection_model(x[permutation], training=True).numpy()
        prediction = selector.model(mask * x, training=False).numpy()
        steps["mask"].append(mask)
        steps["prediction"].append(prediction)
        steps["loss_task"].append(float(selector.loss_fn(target, prediction)))
        steps["penalization"].append(float(mask.mean()))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, x=x, y=target, permutation=permutation,
        selected=selected, factor_loss=lam, threshold=delta, seed=args.seed,
        **{f"step_{k}": np.asarray(v, np.float16) for k, v in steps.items()},
        **{f"history_{k}": np.asarray(v, np.float32) for k, v in history.items() if k != "time"})
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()

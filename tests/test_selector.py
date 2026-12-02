import numpy as np
import pytest
import tensorflow as tf
from tensorflow.keras.utils import to_categorical

from dnfs import FeatureSelector, generate_data
from dnfs.evaluation import svm_score, task_model_score
from dnfs.synthetic import FEATURES


@pytest.fixture(scope="module")
def regression_data():
    df = generate_data(size=300)
    X = df[FEATURES].to_numpy(np.float32)
    y = df["y"].to_numpy(np.float32)
    return X[:200], y[:200], X[200:], y[200:]


def test_invalid_node_lists():
    with pytest.raises(ValueError):
        FeatureSelector(selector_nodes=[10, 20, 9], task_nodes=[10, 5, 1])
    with pytest.raises(ValueError):
        FeatureSelector(selector_nodes=[10, 20, 10], task_nodes=[8, 5, 1])


def test_fit_regression(regression_data):
    tf.keras.utils.set_random_seed(0)
    X_train, y_train, X_val, y_val = regression_data
    selector = FeatureSelector([10, 16, 10], [10, 16, 1], task_activation="linear")
    selector.compile(factor_loss=2.0)
    history = selector.fit(3, X_train, y_train, validation_data=(X_val, y_val), verbose=0)

    assert history["masks"].shape == (10, 3)
    assert np.all((history["masks"] >= 0) & (history["masks"] <= 1))
    for key in ["num", "loss_task", "loss_selection", "penalization", "val_metric", "time"]:
        assert history[key].shape == (3,)
    # The penalization is the mean of the mask, so it equals the mean of the recorded mask.
    np.testing.assert_allclose(history["penalization"], history["masks"].mean(axis=0), rtol=1e-4)
    np.testing.assert_allclose(
        history["loss_selection"],
        2.0 * history["loss_task"] + history["penalization"], rtol=1e-4)

    selected = selector.eval()
    assert selected.ndim == 1
    assert set(selected) <= set(range(10))
    mask = selector.get_mask()
    assert set(np.unique(mask)) <= {0.0, 1.0}
    assert mask.sum() == len(selected)


def test_fit_classification():
    tf.keras.utils.set_random_seed(0)
    df = generate_data(classification=True, size=300)
    X = df[FEATURES].to_numpy(np.float32)
    y = to_categorical(df["y"].to_numpy(), 2)
    selector = FeatureSelector([10, 16, 10], [10, 16, 2], task_activation="softmax")
    selector.compile(factor_loss=3.0, regression=False, loss="categorical_crossentropy",
                     metric="categorical_accuracy")
    history = selector.fit(2, X[:200], y[:200], validation_data=(X[200:], y[200:]), verbose=0)
    assert np.all((history["val_metric"] >= 0) & (history["val_metric"] <= 1))


def test_custom_penalization(regression_data):
    tf.keras.utils.set_random_seed(0)
    X_train, y_train, X_val, y_val = regression_data
    selector = FeatureSelector([10, 16, 10], [10, 16, 1], task_activation="linear")
    selector.compile(factor_loss=1.0, penalization_fn=lambda m: 0.0 * tf.reduce_mean(m))
    history = selector.fit(1, X_train, y_train, validation_data=(X_val, y_val), verbose=0)
    np.testing.assert_allclose(history["penalization"], 0.0)


def test_eval_counts_epochs_in_window():
    selector = FeatureSelector([4, 8, 4], [4, 8, 1])
    epochs = 20
    selector.masks = np.zeros((4, epochs))
    selector.masks[0, :] = 0.5          # always selected
    selector.masks[1, 10:] = 0.5        # selected in the whole window
    selector.masks[2, 10:14] = 0.5      # selected in 4 of 10 window epochs
    selector.masks[3, :] = 0.005        # below the threshold
    selector.threshold = 0.01
    selector.last_epoch = epochs - 1
    selector.epochs_run = epochs
    np.testing.assert_array_equal(selector.eval(window_size=10, p=0.75), [0, 1])
    np.testing.assert_array_equal(selector.eval(window_size=10, p=0.3), [0, 1, 2])


def test_early_stopping_rule():
    selector = FeatureSelector([10, 16, 10], [10, 16, 1], task_activation="linear")
    selector.compile(factor_loss=2.0, early_stopping=(1, 1))
    # Regression: stop once the metric is worse than one epoch earlier.
    selector.val_metric_container = np.array([1.0, 0.5, 0.6, 0.7])
    assert selector._should_stop(3)
    selector.val_metric_container = np.array([1.0, 0.5, 0.4, 0.3])
    assert not selector._should_stop(3)


def test_evaluation_helpers(regression_data):
    tf.keras.utils.set_random_seed(0)
    X_train, y_train, X_val, y_val = regression_data
    mae_all = svm_score(X_train, y_train, X_val, y_val)
    mae_sel = svm_score(X_train, y_train, X_val, y_val, features=[0, 1, 2, 3])
    assert mae_all > 0 and mae_sel > 0
    score = task_model_score([10, 16, 1], X_train, y_train, X_val, y_val, features=[0, 1, 2, 3],
                             task_activation="linear", epochs=2)
    assert score > 0

"""Retraining on selected features, as used for Tables 2 and C.6."""

import numpy as np
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.svm import SVC, SVR

from .selector import build_mlp, default_optimizer


def _columns(X, features):
    X = np.asarray(X, dtype=np.float32)
    return X if features is None else X[:, np.asarray(features)]


def task_model_score(task_nodes, X_train, y_train, X_val, y_val, features=None,
                     task_activation="relu", regression=True, epochs=100,
                     batch_size=32, verbose=0):
    """Train a new task network on all or on the selected features.

    The network has the architecture of the DNFS task network, with the input
    layer resized to the number of features used. Returns the validation MAE
    (regression) or accuracy (classification) after the last epoch.
    """
    X_train = _columns(X_train, features)
    X_val = _columns(X_val, features)
    nodes = [X_train.shape[1]] + list(task_nodes[1:])
    model = build_mlp(nodes, task_activation)
    if regression:
        model.compile(optimizer=default_optimizer(), loss="mse", metrics=["mae"])
    else:
        model.compile(optimizer=default_optimizer(), loss="categorical_crossentropy",
                      metrics=["categorical_accuracy"])
    model.fit(X_train, np.asarray(y_train, dtype=np.float32), epochs=epochs,
              batch_size=batch_size, verbose=verbose)
    _, score = model.evaluate(X_val, np.asarray(y_val, dtype=np.float32), verbose=0)
    return float(score)


def svm_score(X_train, y_train, X_val, y_val, features=None, regression=True,
              C=1.0, epsilon=0.01):
    """Fit an RBF SVR/SVC on all or on the selected features (Appendix C).

    Labels for classification are class indices, not one-hot vectors.
    Returns the validation MAE (regression) or accuracy (classification).
    """
    X_train = _columns(X_train, features)
    X_val = _columns(X_val, features)
    if regression:
        model = SVR(kernel="rbf", C=C, epsilon=epsilon)
        model.fit(X_train, np.ravel(y_train))
        return float(mean_absolute_error(np.ravel(y_val), model.predict(X_val)))
    model = SVC(kernel="rbf", C=C)
    model.fit(X_train, y_train)
    return float(accuracy_score(y_val, model.predict(X_val)))

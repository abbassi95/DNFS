"""Dual-network feature selection (DNFS), Algorithm 1 of Abbassi et al. (2025)."""

from time import perf_counter

import numpy as np
import tensorflow as tf
from tensorflow import keras


def _keras_major_version():
    version = getattr(keras, "__version__", None) or tf.__version__
    return int(version.split(".")[0])


def default_optimizer():
    """Return a new Adam optimizer with default settings.

    The paper used the legacy Keras optimizer. It is used when available
    (Keras 2); Keras 3 only has the new implementation.
    """
    legacy = getattr(keras.optimizers, "legacy", None)
    if legacy is not None and _keras_major_version() < 3:
        return legacy.Adam()
    return keras.optimizers.Adam()


def build_mlp(nodes, output_activation=None, dropout=None):
    """Build a fully connected network with layer sizes ``nodes``.

    Hidden layers use ReLU. If ``dropout`` is given, a dropout layer with
    that rate follows every hidden layer.
    """
    inputs = keras.Input(shape=(nodes[0],))
    x = inputs
    for units in nodes[1:-1]:
        x = keras.layers.Dense(units, activation="relu")(x)
        if dropout:
            x = keras.layers.Dropout(dropout)(x)
    outputs = keras.layers.Dense(nodes[-1], activation=output_activation)(x)
    return keras.Model(inputs=inputs, outputs=outputs)


def select_features(masks, epochs_run, threshold=0.01, p=0.75, window_size=None):
    """Return the indices of features selected from recorded masks (Section 6.5).

    ``masks`` has shape (num_features, epochs). A feature is selected if its
    mask entry exceeds ``threshold`` in more than a fraction ``p`` of the
    epochs from ``window_size`` (default: half of the epochs run) to the
    last epoch run.
    """
    if window_size is None:
        window_size = int((epochs_run - 1) * 0.5)
    min_count = int(p * (epochs_run - window_size))
    counts = np.sum(masks[:, window_size:epochs_run] > threshold, axis=1)
    return np.flatnonzero(counts > min_count)


class FeatureSelector:
    """Task network and selection network trained jointly.

    The selection network maps a shuffled batch to a mask in [0, 1]^d
    (sigmoid output). The mask multiplies the unshuffled batch, the task
    network takes one optimizer step on the masked batch, and the selection
    network then minimises ``factor_loss * task_loss + penalization(mask)``,
    see Eqs. (1) and (2) of the paper.

    Parameters
    ----------
    selector_nodes : sequence of int
        Layer sizes of the selection network. First and last entry must equal
        the number of features.
    task_nodes : sequence of int
        Layer sizes of the task network. First entry is the number of
        features, last entry the output size.
    task_activation : str
        Output activation of the task network ("linear" or "relu" for
        regression, "softmax" for classification).
    dropout : float
        Dropout rate after each hidden layer of the selection network
        (0.5 in the paper).
    """

    def __init__(self, selector_nodes, task_nodes, task_activation="relu", dropout=0.5):
        selector_nodes = list(selector_nodes)
        task_nodes = list(task_nodes)
        if selector_nodes[0] != selector_nodes[-1] or selector_nodes[-1] != task_nodes[0]:
            raise ValueError(
                "selector_nodes must start and end with the number of features "
                f"and match task_nodes[0]; got {selector_nodes} and {task_nodes}."
            )

        self.num_features = task_nodes[0]
        self.selection_model = build_mlp(selector_nodes, "sigmoid", dropout=dropout)
        self.model = build_mlp(task_nodes, task_activation)
        self.compiled = False

    def compile(self,
                factor_loss,
                regression=True,
                loss="mse",
                metric="mae",
                optimizer=None,
                selection_optimizer=None,
                penalization_fn=tf.reduce_mean,
                threshold=0.01,
                early_stopping=None,
                verbose=0):
        """Set losses, optimizers and selection settings.

        Parameters
        ----------
        factor_loss : float
            Weight lambda of the task loss in the selection loss, Eq. (2).
        regression : bool
            Direction of the early stopping check (lower metric is better
            for regression, higher for classification).
        loss : {"mse", "categorical_crossentropy"}
        metric : {"mae", "categorical_accuracy"}
        optimizer, selection_optimizer : keras optimizer, optional
            Optimizers of the task and selection network. Default: Adam.
        penalization_fn : callable
            Penalization p(m) of the mask. Default: arithmetic mean.
        threshold : float
            delta in Section 6.5. Mask entries above it count as selected.
        early_stopping : tuple (patience, window), optional
            After ``patience`` epochs, stop when the validation metric has
            not improved on the value from ``window`` epochs earlier.
        verbose : int
            2 prints both model summaries.
        """
        if verbose == 2:
            self.model.summary()
            self.selection_model.summary()

        self.regression = regression

        if early_stopping:
            self.early_stopping = True
            self.patience, self.tracking_window_size = early_stopping
        else:
            self.early_stopping = False

        if metric == "categorical_accuracy":
            self.train_metric = keras.metrics.CategoricalAccuracy()
            self.metric = keras.metrics.CategoricalAccuracy()
        elif metric == "mae":
            self.train_metric = keras.metrics.MeanAbsoluteError()
            self.metric = keras.metrics.MeanAbsoluteError()
        else:
            raise ValueError("metric must be 'mae' or 'categorical_accuracy'.")

        if loss == "mse":
            self.loss_fn = keras.losses.MeanSquaredError()
        elif loss == "categorical_crossentropy":
            self.loss_fn = keras.losses.CategoricalCrossentropy()
        else:
            raise ValueError("loss must be 'mse' or 'categorical_crossentropy'.")

        self.penalization_fn = penalization_fn
        self.optimizer = optimizer or default_optimizer()
        self.selection_optimizer = selection_optimizer or default_optimizer()
        self.factor_loss = factor_loss
        self.threshold = threshold
        self.compiled = True

    @staticmethod
    def _prepare(X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        return X, y

    def fit(self, epochs, X_train, y_train, batch_size=32, validation_data=None, verbose=2):
        """Train both networks and record the mask after every epoch.

        Classification targets must be one-hot encoded. Returns a dict of
        per-epoch arrays; ``masks`` has shape (num_features, epochs) and holds
        the mask averaged over the batches of each epoch.
        """
        if not self.compiled:
            raise RuntimeError("Call compile() before fit().")
        if validation_data is None:
            raise ValueError("validation_data=(X_val, y_val) is required.")

        self.verbose = verbose
        self.epochs = epochs

        X_train, y_train = self._prepare(X_train, y_train)
        X_val, y_val = self._prepare(*validation_data)

        train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
        train_dataset = train_dataset.shuffle(buffer_size=len(X_train)).batch(batch_size)
        val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(batch_size)
        num_train_batches = len(train_dataset)
        num_val_batches = len(val_dataset)

        self.train_metric_container = np.zeros(epochs)
        self.val_metric_container = np.zeros(epochs)
        self.penalization = np.zeros(epochs)
        self.loss_selection = np.zeros(epochs)
        self.loss_task = np.zeros(epochs)
        self.num = np.zeros(epochs)
        self.masks = np.zeros((self.num_features, epochs))
        self.epoch_time = np.zeros(epochs)

        for epoch in range(epochs):
            start = perf_counter()

            for x, y in train_dataset:
                loss_selection, loss_task, penalization, mask = self.selection_train_step(x, y)
                self.masks[:, epoch] += mask.numpy()
                self.loss_selection[epoch] += float(loss_selection)
                self.loss_task[epoch] += float(loss_task)
                self.penalization[epoch] += float(penalization)
                self.train_metric_container[epoch] += float(self.train_metric.result())
                self.train_metric.reset_state()

            self.masks[:, epoch] /= num_train_batches
            self.loss_selection[epoch] /= num_train_batches
            self.loss_task[epoch] /= num_train_batches
            self.penalization[epoch] /= num_train_batches
            self.train_metric_container[epoch] /= num_train_batches
            self.num[epoch] = np.count_nonzero(self.masks[:, epoch] > self.threshold)

            for x, y in val_dataset:
                self.val_step(x, y)
                self.val_metric_container[epoch] += float(self.metric.result())
                self.metric.reset_state()
            self.val_metric_container[epoch] /= num_val_batches

            self.epoch_time[epoch] = perf_counter() - start

            if verbose >= 1:
                print(
                    f"Epoch {epoch + 1}/{epochs}: selected {int(self.num[epoch])}, "
                    f"train metric {self.train_metric_container[epoch]:.4f}, "
                    f"val metric {self.val_metric_container[epoch]:.4f}, "
                    f"selection loss {self.loss_selection[epoch]:.4f}, "
                    f"task loss {self.loss_task[epoch]:.4f}, "
                    f"penalization {self.penalization[epoch]:.4f}, "
                    f"{self.epoch_time[epoch]:.2f} s"
                )
                if verbose == 1:
                    print(np.array2string(self.masks[:, epoch], precision=2, suppress_small=True))

            if self._should_stop(epoch):
                break

        self.last_epoch = epoch
        self.epochs_run = epoch + 1

        return {
            "masks": self.masks,
            "num": self.num,
            "loss_task": self.loss_task,
            "loss_selection": self.loss_selection,
            "penalization": self.penalization,
            "train_metric": self.train_metric_container,
            "val_metric": self.val_metric_container,
            "time": self.epoch_time,
        }

    def _should_stop(self, epoch):
        """Early stopping on the validation metric of the task network."""
        if not self.early_stopping or epoch <= self.patience + self.tracking_window_size:
            return False
        index = epoch - self.tracking_window_size
        reference = self.val_metric_container[index]
        later = self.val_metric_container[index + 1:epoch + 1]
        if self.regression:
            return bool(np.all(reference < later))
        return bool(np.all(reference > later))

    def eval(self, window_size=None, threshold=None, p=0.75):
        """Return the indices of the selected features (Section 6.5).

        A feature is selected if its mask entry exceeds ``threshold`` in more
        than a fraction ``p`` of the epochs in the selection interval, which
        starts at epoch ``window_size`` (default: half of the epochs run) and
        ends at the last epoch run.
        """
        if threshold is not None:
            self.threshold = threshold
        self.selected_features = select_features(self.masks, self.epochs_run, self.threshold,
                                                 p=p, window_size=window_size)
        return self.selected_features

    def get_mask(self):
        """Return a binary mask of the features selected by ``eval``."""
        m = np.zeros((self.num_features,))
        m[self.selected_features] = 1
        return m

    @tf.function
    def selection_train_step(self, x, y):
        """One update of the task network followed by one of the selection network."""
        # Shuffling inside the graph gives a new permutation for every batch.
        x_shuffle = tf.random.shuffle(x)

        with tf.GradientTape() as tape:
            mask = self.selection_model(x_shuffle, training=True)
            masked_x = mask * x

            self.train_step(masked_x, y)
            pred = self.model(masked_x, training=False)

            loss_task = self.loss_fn(y, pred)
            penalization = self.penalization_fn(mask)
            loss_selection = self.factor_loss * loss_task + penalization

        gradients = tape.gradient(loss_selection, self.selection_model.trainable_variables)
        self.selection_optimizer.apply_gradients(
            zip(gradients, self.selection_model.trainable_variables))
        self.train_metric.update_state(y, pred)

        return loss_selection, loss_task, penalization, tf.reduce_mean(mask, axis=0)

    @tf.function
    def train_step(self, x, y):
        """One optimizer step of the task network on the masked batch."""
        with tf.GradientTape() as tape:
            pred = self.model(x, training=True)
            loss = self.loss_fn(y, pred)
        grads = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
        return loss

    @tf.function
    def val_step(self, x, y):
        """Validation loss of the task network on masked inputs."""
        mask = self.selection_model(x, training=False)
        pred = self.model(mask * x, training=False)
        self.metric.update_state(y, pred)
        return self.loss_fn(y, pred)

"""
models.py
---------
Model builder functions and experiment configurations for the
Stroke Prediction deep learning project.

Usage:
    from src.models import build_model, run_experiment
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.utils.class_weight import compute_class_weight

SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)


def build_model(input_dim: int, hidden: list = None, dropout: float = 0.0,
                lr: float = 0.001) -> keras.Model:
    """
    Build a fully connected (MLP) binary classifier.

    Parameters
    ----------
    input_dim : int
        Number of input features (after preprocessing).
    hidden : list of int
        Sizes of hidden layers, e.g. [32, 16].
    dropout : float
        Dropout rate after each hidden layer (0.0 = no dropout).
    lr : float
        Adam learning rate.

    Returns
    -------
    Compiled Keras Sequential model.
    """
    if hidden is None:
        hidden = [32, 16]

    model = keras.Sequential()
    model.add(layers.Input(shape=(input_dim,)))

    for n_units in hidden:
        model.add(layers.Dense(n_units, activation="relu"))
        if dropout > 0.0:
            model.add(layers.Dropout(dropout))

    model.add(layers.Dense(1, activation="sigmoid"))  # binary output

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ]
    )
    return model


def get_class_weights(y_train):
    """
    Compute balanced class weights to counter the ~5% stroke imbalance.

    The stroke class receives a weight proportional to how underrepresented it is,
    so the model pays more attention to stroke patients during training.
    """
    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    class_weights = {0: weights[0], 1: weights[1]}
    print(f"Class weights → no-stroke: {class_weights[0]:.3f}  |  stroke: {class_weights[1]:.3f}")
    return class_weights


def run_experiment(name: str, X_train, y_train, X_val, y_val,
                   hidden=None, dropout=0.0, lr=0.001,
                   epochs=100, batch_size=32,
                   use_early_stopping=False, patience=8,
                   class_weights=None, verbose=0):
    """
    Train a single experiment and return the model + history.

    Parameters
    ----------
    name : str
        Human-readable name, e.g. "Experiment A".
    use_early_stopping : bool
        If True, adds EarlyStopping(monitor='val_loss', restore_best_weights=True).
    patience : int
        Patience for early stopping.
    class_weights : dict or None
        Class weight dict {0: w0, 1: w1} from get_class_weights().

    Returns
    -------
    model : trained Keras model
    history : Keras History object
    """
    if hidden is None:
        hidden = [32, 16]

    input_dim = X_train.shape[1]
    model = build_model(input_dim, hidden=hidden, dropout=dropout, lr=lr)

    callbacks = []
    if use_early_stopping:
        callbacks.append(
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=patience,
                restore_best_weights=True
            )
        )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=verbose
    )

    epochs_run = len(history.history["loss"])
    val_recall = history.history["val_recall"][-1]
    print(f"{name} → trained {epochs_run} epochs  |  final val_recall: {val_recall:.3f}")
    return model, history


# ── Predefined experiment configurations ──────────────────────────────────────

EXPERIMENTS = {
    "A": {
        "name": "Experiment A — Baseline MLP",
        "description": "2 hidden layers (32, 16), class weights, no dropout, 50 epochs.",
        "hidden": [32, 16], "dropout": 0.0, "lr": 0.001,
        "epochs": 50, "use_early_stopping": False,
    },
    "B": {
        "name": "Experiment B — Dropout Regularization",
        "description": "Same as A + Dropout(0.3) to reduce overfitting.",
        "hidden": [32, 16], "dropout": 0.3, "lr": 0.001,
        "epochs": 50, "use_early_stopping": False,
    },
    "C": {
        "name": "Experiment C — Dropout + Early Stopping (Final Model)",
        "description": "Same as B + EarlyStopping(patience=8). Stops automatically at best val_loss.",
        "hidden": [32, 16], "dropout": 0.3, "lr": 0.001,
        "epochs": 100, "use_early_stopping": True, "patience": 8,
    },
}

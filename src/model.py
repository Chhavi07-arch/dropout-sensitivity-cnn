"""
CNN architecture for the dropout study.

A single function, :func:`build_cnn`, returns a freshly compiled model whose
*only* configurable knob is the dropout rate. Everything else — layer sizes,
activations, optimizer, loss — is fixed by the :class:`ExperimentConfig`, which
is exactly the controlled-experiment requirement of the project.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models

from .config import CONFIG, ExperimentConfig


def build_cnn(
    dropout_rate: float,
    config: ExperimentConfig = CONFIG,
    name: str | None = None,
) -> tf.keras.Model:
    """Construct and compile the project CNN for a given dropout rate.

    Architecture (identical for every experiment)::

        Input(28x28x1)
          -> Conv2D(32, 3x3, ReLU) -> MaxPool2D -> Dropout(r)
          -> Conv2D(64, 3x3, ReLU) -> MaxPool2D -> Dropout(r)
          -> Flatten -> Dense(128, ReLU) -> Dropout(r)
          -> Dense(10, Softmax)

    Parameters
    ----------
    dropout_rate:
        The fraction of units to drop. ``0.0`` disables dropout entirely
        (the overfitting baseline). When ``0.0`` the ``Dropout`` layers are
        still added for architectural symmetry but are effectively no-ops.
    config:
        Hyper-parameters held constant across the study.
    name:
        Optional model name (defaults to a dropout-tagged name).

    Returns
    -------
    tf.keras.Model
        A compiled model ready for ``.fit``.
    """
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError(f"dropout_rate must be in [0, 1); got {dropout_rate}")

    model_name = name or f"cnn_{config.tag(dropout_rate)}"

    model = models.Sequential(name=model_name)
    model.add(layers.Input(shape=config.img_shape))

    # ---- Convolutional block 1 -------------------------------------------- #
    model.add(layers.Conv2D(32, (3, 3), activation="relu", name="conv1"))
    model.add(layers.MaxPooling2D((2, 2), name="pool1"))
    model.add(layers.Dropout(dropout_rate, name="drop1"))

    # ---- Convolutional block 2 -------------------------------------------- #
    model.add(layers.Conv2D(64, (3, 3), activation="relu", name="conv2"))
    model.add(layers.MaxPooling2D((2, 2), name="pool2"))
    model.add(layers.Dropout(dropout_rate, name="drop2"))

    # ---- Classifier head -------------------------------------------------- #
    model.add(layers.Flatten(name="flatten"))
    model.add(layers.Dense(128, activation="relu", name="dense1"))
    model.add(layers.Dropout(dropout_rate, name="drop3"))
    model.add(layers.Dense(config.num_classes, activation="softmax", name="logits"))

    optimizer = tf.keras.optimizers.Adam(learning_rate=config.learning_rate)
    model.compile(
        optimizer=optimizer,
        loss=config.loss,
        metrics=["accuracy"],
    )
    return model


def count_params(model: tf.keras.Model) -> int:
    """Return the number of trainable parameters (handy for the report)."""
    return int(sum(tf.size(w).numpy() for w in model.trainable_weights))

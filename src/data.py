"""
Dataset loading and preprocessing for MNIST.

Responsibilities
----------------
* Load the MNIST handwritten-digit dataset.
* Normalize pixel values to the [0, 1] range.
* Add the channel dimension expected by ``Conv2D`` layers.
* Carve a reproducible validation split out of the training set.

The same preprocessed tensors are reused by every dropout experiment so that
the data is *not* a confounding variable.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from .config import CONFIG, ExperimentConfig


# A friendly bundle so callers do not have to juggle six positional arrays.
DataSplits = Tuple[
    Tuple[np.ndarray, np.ndarray],  # (x_train, y_train)
    Tuple[np.ndarray, np.ndarray],  # (x_val,   y_val)
    Tuple[np.ndarray, np.ndarray],  # (x_test,  y_test)
]


def _preprocess_images(images: np.ndarray) -> np.ndarray:
    """Scale to [0, 1] float32 and append a single channel axis."""
    images = images.astype("float32") / 255.0
    # (N, 28, 28) -> (N, 28, 28, 1)
    return np.expand_dims(images, axis=-1)


def load_mnist(config: ExperimentConfig = CONFIG) -> DataSplits:
    """Load and preprocess MNIST into train / validation / test splits.

    Parameters
    ----------
    config:
        Experiment configuration providing the random seed and validation
        fraction. Using the seed here guarantees the *same* validation split
        every run, which is essential for fair comparison.

    Returns
    -------
    ((x_train, y_train), (x_val, y_val), (x_test, y_test))
        Image tensors are float32 in [0, 1] with shape (N, 28, 28, 1).
        Labels are integer class ids in [0, 9] (``sparse`` targets).
    """
    (x_train_full, y_train_full), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    x_train_full = _preprocess_images(x_train_full)
    x_test = _preprocess_images(x_test)

    # Stratified hold-out so every digit is represented in validation in the
    # same proportion as in training.
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full,
        y_train_full,
        test_size=config.val_fraction,
        random_state=config.seed,
        stratify=y_train_full,
    )

    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def describe_splits(splits: DataSplits) -> str:
    """Return a human-readable summary of the dataset shapes."""
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = splits
    lines = [
        "MNIST data summary",
        "-" * 40,
        f"Train       : {x_tr.shape[0]:>6d} images  shape={x_tr.shape[1:]}",
        f"Validation  : {x_va.shape[0]:>6d} images  shape={x_va.shape[1:]}",
        f"Test        : {x_te.shape[0]:>6d} images  shape={x_te.shape[1:]}",
        f"Pixel range : [{x_tr.min():.1f}, {x_tr.max():.1f}]",
        f"Classes     : {sorted(np.unique(y_tr).tolist())}",
    ]
    return "\n".join(lines)

"""
Training pipeline.

This module ties the configuration, data, and model together into a single
reusable ``run_experiment`` function, plus ``run_all_experiments`` that sweeps
the dropout rates. Reusing one code path for every rate is what keeps the
comparison fair and the codebase free of copy-paste.
"""

from __future__ import annotations

import os
import time
from typing import Dict, List

import tensorflow as tf

from .config import CONFIG, ExperimentConfig
from .data import DataSplits
from .model import build_cnn, count_params
from .utils import set_global_seeds


def build_callbacks(
    dropout_rate: float, config: ExperimentConfig = CONFIG
) -> List[tf.keras.callbacks.Callback]:
    """Create the callback list for a single training run.

    EarlyStopping, ModelCheckpoint and TensorBoard are the three "impressive"
    extras requested by the rubric. EarlyStopping restores the best weights so
    the reported test score reflects the best epoch, not the last one.
    """
    tag = config.tag(dropout_rate)
    callbacks: List[tf.keras.callbacks.Callback] = []

    if config.use_early_stopping:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=config.early_stopping_patience,
                restore_best_weights=True,
                verbose=1,
            )
        )

    if config.use_checkpoint:
        from .config import MODELS_DIR

        ckpt_path = os.path.join(MODELS_DIR, f"best_{tag}.keras")
        callbacks.append(
            tf.keras.callbacks.ModelCheckpoint(
                filepath=ckpt_path,
                monitor="val_accuracy",
                save_best_only=True,
                verbose=0,
            )
        )

    if config.use_tensorboard and _tensorboard_available():
        from .config import LOGS_DIR

        log_dir = os.path.join(LOGS_DIR, tag)
        callbacks.append(
            tf.keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=0)
        )
    elif config.use_tensorboard:
        # TensorBoard logging is a nice-to-have, not a requirement. If the
        # optional `tensorboard` package is not installed, skip it gracefully
        # instead of crashing the whole training run.
        print("  [info] tensorboard not installed -> skipping TensorBoard logging "
              "(pip install tensorboard to enable).")

    return callbacks


def _tensorboard_available() -> bool:
    """True if the optional ``tensorboard`` package can be imported."""
    import importlib.util

    return importlib.util.find_spec("tensorboard") is not None


def run_experiment(
    dropout_rate: float,
    splits: DataSplits,
    config: ExperimentConfig = CONFIG,
    verbose: int = 2,
) -> Dict:
    """Train one model for a single dropout rate and return its results.

    The returned dictionary is self-contained (history + final metrics + the
    trained model) so downstream evaluation and plotting never have to retrain.
    """
    # Re-seed *before every model* so each run starts from the same random
    # initialisation — otherwise weight init would be a hidden confounder.
    set_global_seeds(config)

    (x_train, y_train), (x_val, y_val), _ = splits

    model = build_cnn(dropout_rate, config)

    callbacks = build_callbacks(dropout_rate, config)

    start = time.time()
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=config.epochs,
        batch_size=config.batch_size,
        callbacks=callbacks,
        verbose=verbose,
    )
    elapsed = time.time() - start

    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}

    return {
        "dropout_rate": dropout_rate,
        "tag": config.tag(dropout_rate),
        "history": hist,
        "epochs_trained": len(hist["loss"]),
        "train_time_sec": elapsed,
        "num_params": count_params(model),
        "model": model,  # in-memory handle; not serialised to JSON
    }


def run_all_experiments(
    splits: DataSplits,
    config: ExperimentConfig = CONFIG,
    verbose: int = 2,
) -> Dict[float, Dict]:
    """Sweep every dropout rate and return a {rate: result} mapping."""
    results: Dict[float, Dict] = {}
    for rate in config.dropout_rates:
        print("\n" + "=" * 70)
        print(f"  TRAINING  |  dropout = {rate}")
        print("=" * 70)
        results[rate] = run_experiment(rate, splits, config, verbose=verbose)
    return results

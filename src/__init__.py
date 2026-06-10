"""
Dropout Rate Sensitivity Analysis in CNN-based Image Classification.

A small, modular toolkit for running controlled experiments that vary *only*
the dropout rate of a fixed CNN on MNIST, and for analysing the effect on
overfitting, convergence, accuracy, and robustness.

Typical usage::

    from src import (
        CONFIG, ensure_dirs, set_global_seeds, load_mnist,
        run_all_experiments, evaluate_all, build_comparison_table,
    )

    ensure_dirs()
    set_global_seeds()
    splits = load_mnist()
    results = run_all_experiments(splits)
    evaluate_all(results, splits)
    print(build_comparison_table(results))
"""

from .config import (
    CONFIG,
    ExperimentConfig,
    ensure_dirs,
    GRAPHS_DIR,
    CONFUSION_DIR,
    MODELS_DIR,
    METRICS_DIR,
    LOGS_DIR,
)
from .data import load_mnist, describe_splits
from .model import build_cnn, count_params
from .train import run_experiment, run_all_experiments, build_callbacks
from .evaluate import (
    evaluate_result,
    evaluate_all,
    build_comparison_table,
    confusion_for,
    classification_text,
    best_dropout,
    serialisable_summary,
)
from .robustness import add_gaussian_noise, evaluate_robustness, robustness_table
from .utils import set_global_seeds, save_json, load_json
from . import visualize

__all__ = [
    "CONFIG",
    "ExperimentConfig",
    "ensure_dirs",
    "GRAPHS_DIR",
    "CONFUSION_DIR",
    "MODELS_DIR",
    "METRICS_DIR",
    "LOGS_DIR",
    "load_mnist",
    "describe_splits",
    "build_cnn",
    "count_params",
    "run_experiment",
    "run_all_experiments",
    "build_callbacks",
    "evaluate_result",
    "evaluate_all",
    "build_comparison_table",
    "confusion_for",
    "classification_text",
    "best_dropout",
    "serialisable_summary",
    "add_gaussian_noise",
    "evaluate_robustness",
    "robustness_table",
    "set_global_seeds",
    "save_json",
    "load_json",
    "visualize",
]

__version__ = "1.0.0"

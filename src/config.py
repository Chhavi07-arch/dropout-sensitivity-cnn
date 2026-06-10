"""
Central configuration for the Dropout Rate Sensitivity Analysis project.

Everything that defines an experiment lives here so that the *only* variable
that changes across runs is the dropout rate. This is what makes the study a
scientifically valid controlled experiment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Tuple


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
# Resolve paths relative to the project root (the parent of this `src/` folder)
# so the code works the same whether it is run from a notebook, a script, or
# Google Colab.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
GRAPHS_DIR = os.path.join(OUTPUTS_DIR, "graphs")
CONFUSION_DIR = os.path.join(OUTPUTS_DIR, "confusion_matrix")
MODELS_DIR = os.path.join(OUTPUTS_DIR, "saved_models")
METRICS_DIR = os.path.join(OUTPUTS_DIR, "metrics")
LOGS_DIR = os.path.join(OUTPUTS_DIR, "logs")

ALL_DIRS = [OUTPUTS_DIR, GRAPHS_DIR, CONFUSION_DIR, MODELS_DIR, METRICS_DIR, LOGS_DIR]


def ensure_dirs() -> None:
    """Create every output directory if it does not already exist."""
    for d in ALL_DIRS:
        os.makedirs(d, exist_ok=True)


# --------------------------------------------------------------------------- #
# Experiment configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ExperimentConfig:
    """Immutable container for every hyper-parameter of the study.

    The fields below are held *constant* across all experiments. Only
    ``dropout_rates`` is swept. Keeping this object frozen prevents accidental
    mutation that would silently break the controlled-experiment guarantee.
    """

    # Reproducibility
    seed: int = 42

    # The single independent variable of the whole study.
    dropout_rates: Tuple[float, ...] = (0.0, 0.2, 0.5, 0.7)

    # Data
    num_classes: int = 10
    img_shape: Tuple[int, int, int] = (28, 28, 1)
    val_fraction: float = 0.1  # fraction of the 60k train set held out for validation

    # Training (identical for every dropout rate)
    epochs: int = 20
    batch_size: int = 64
    learning_rate: float = 1e-3  # Adam default, stated explicitly for the report
    optimizer: str = "adam"
    loss: str = "sparse_categorical_crossentropy"

    # Callbacks
    use_early_stopping: bool = True
    early_stopping_patience: int = 5
    use_checkpoint: bool = True
    use_tensorboard: bool = True

    # Robustness experiment
    noise_levels: Tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7)

    def tag(self, dropout_rate: float) -> str:
        """A filesystem-safe identifier for a given dropout rate."""
        return f"dropout_{dropout_rate:.2f}".replace(".", "p")


# A ready-to-use default instance imported throughout the project.
CONFIG = ExperimentConfig()

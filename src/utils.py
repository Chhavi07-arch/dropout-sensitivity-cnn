"""Small cross-cutting helpers (reproducibility, JSON I/O)."""

from __future__ import annotations

import json
import os
import random
from typing import Any, Dict

import numpy as np
import tensorflow as tf

from .config import CONFIG, ExperimentConfig


def set_global_seeds(config: ExperimentConfig = CONFIG) -> None:
    """Seed every source of randomness for reproducible runs.

    Seeding Python's ``random``, NumPy, *and* TensorFlow — plus the
    ``PYTHONHASHSEED`` environment variable — is what lets two runs of the
    notebook produce the same numbers, so any difference in results can be
    attributed to the dropout rate alone.
    """
    seed = config.seed
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def save_json(obj: Dict[str, Any], path: str) -> None:
    """Write a dictionary to ``path`` as pretty-printed JSON."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)


def load_json(path: str) -> Dict[str, Any]:
    """Read a JSON file back into a dictionary."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _json_default(value: Any) -> Any:
    """Make NumPy scalars / arrays JSON-serialisable."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value)} is not JSON serialisable")

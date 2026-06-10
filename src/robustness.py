"""
Bonus experiment: robustness to input noise.

Adds zero-mean Gaussian noise of increasing strength to the *test* images and
measures how each dropout model's accuracy degrades. The hypothesis is that a
moderately regularized model has learned more robust features and therefore
decays more gracefully than the un-regularized baseline.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from .config import CONFIG, ExperimentConfig
from .data import DataSplits
from .utils import set_global_seeds


def add_gaussian_noise(images: np.ndarray, sigma: float) -> np.ndarray:
    """Return a noisy copy of ``images`` clipped back to the valid [0, 1] range.

    Parameters
    ----------
    images:
        Float tensor in [0, 1] with shape (N, 28, 28, 1).
    sigma:
        Standard deviation of the additive Gaussian noise. ``0`` returns a
        clean copy.
    """
    if sigma <= 0:
        return images.copy()
    noise = np.random.normal(loc=0.0, scale=sigma, size=images.shape)
    return np.clip(images + noise, 0.0, 1.0).astype("float32")


def evaluate_robustness(
    results: Dict[float, Dict],
    splits: DataSplits,
    config: ExperimentConfig = CONFIG,
) -> Dict[float, Dict[float, float]]:
    """Evaluate every trained model across the configured noise levels.

    Returns
    -------
    dict
        ``{dropout_rate: {noise_std: test_accuracy}}``.
    """
    (_, _), (_, _), (x_test, y_test) = splits
    robustness: Dict[float, Dict[float, float]] = {}

    for rate in sorted(results):
        model = results[rate]["model"]
        per_noise: Dict[float, float] = {}
        for sigma in config.noise_levels:
            # Re-seed so the *same* noise is applied to every model — making the
            # comparison across dropout rates fair.
            set_global_seeds(config)
            x_noisy = add_gaussian_noise(x_test, sigma)
            _, acc = model.evaluate(x_noisy, y_test, verbose=0)
            per_noise[sigma] = float(acc)
        robustness[rate] = per_noise
        print(f"dropout {rate}: " +
              ", ".join(f"σ={s}->{a:.3f}" for s, a in per_noise.items()))

    return robustness


def robustness_table(robustness: Dict[float, Dict[float, float]]):
    """Convert the robustness mapping to a tidy DataFrame (rows=dropout)."""
    import pandas as pd

    df = pd.DataFrame(robustness).T
    df.index.name = "Dropout"
    df.columns = [f"σ={c}" for c in df.columns]
    return df.round(4)

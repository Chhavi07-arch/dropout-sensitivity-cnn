"""
Evaluation, metric extraction, and comparison-table construction.

Turns the raw training results from :mod:`train` into the quantitative
artefacts the report needs: per-model test scores, the generalization gap,
confusion matrices, classification reports, and a tidy comparison ``DataFrame``.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from .config import CONFIG, ExperimentConfig
from .data import DataSplits


def _epochs_to_converge(val_acc: list, target_ratio: float = 0.99) -> int:
    """Epoch (1-indexed) at which val-accuracy first reaches ``ratio`` of its max.

    A compact, defensible proxy for "convergence speed": the earlier a model
    reaches 99% of its own best validation accuracy, the faster it converged.
    """
    val_acc = np.asarray(val_acc)
    threshold = val_acc.max() * target_ratio
    reached = np.where(val_acc >= threshold)[0]
    return int(reached[0] + 1) if reached.size else len(val_acc)


def evaluate_result(
    result: Dict,
    splits: DataSplits,
    config: ExperimentConfig = CONFIG,
) -> Dict:
    """Compute final metrics for one trained model and attach them in place.

    Adds keys: ``train_acc``, ``val_acc``, ``test_acc``, ``test_loss``,
    ``gen_gap`` (train - val accuracy), ``epochs_to_converge`` and the
    ``y_pred`` / ``y_true`` arrays used for the confusion matrix.
    """
    (_, _), (_, _), (x_test, y_test) = splits
    model = result["model"]
    hist = result["history"]

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)

    y_prob = model.predict(x_test, verbose=0)
    y_pred = y_prob.argmax(axis=1)

    # Use the *best* epoch's validation accuracy (EarlyStopping restored those
    # weights), and the matching training accuracy, for an honest gap.
    best_epoch = int(np.argmax(hist["val_accuracy"]))
    train_acc = hist["accuracy"][best_epoch]
    val_acc = hist["val_accuracy"][best_epoch]

    result.update(
        {
            "train_acc": float(train_acc),
            "val_acc": float(val_acc),
            "test_acc": float(test_acc),
            "test_loss": float(test_loss),
            "gen_gap": float(train_acc - val_acc),
            "best_epoch": best_epoch + 1,
            "epochs_to_converge": _epochs_to_converge(hist["val_accuracy"]),
            "y_true": y_test,
            "y_pred": y_pred,
            "y_prob": y_prob,
        }
    )
    return result


def evaluate_all(
    results: Dict[float, Dict],
    splits: DataSplits,
    config: ExperimentConfig = CONFIG,
) -> Dict[float, Dict]:
    """Run :func:`evaluate_result` for every dropout rate."""
    for rate in results:
        evaluate_result(results[rate], splits, config)
    return results


def build_comparison_table(results: Dict[float, Dict]) -> pd.DataFrame:
    """Assemble the headline comparison table across dropout rates."""
    rows = []
    for rate in sorted(results):
        r = results[rate]
        rows.append(
            {
                "Dropout": rate,
                "Train Acc": round(r["train_acc"], 4),
                "Val Acc": round(r["val_acc"], 4),
                "Test Acc": round(r["test_acc"], 4),
                "Test Loss": round(r["test_loss"], 4),
                "Gen. Gap": round(r["gen_gap"], 4),
                "Epochs→Converge": r["epochs_to_converge"],
                "Epochs Trained": r["epochs_trained"],
                "Train Time (s)": round(r["train_time_sec"], 1),
            }
        )
    df = pd.DataFrame(rows).set_index("Dropout")
    return df


def confusion_for(results: Dict[float, Dict], dropout_rate: float) -> np.ndarray:
    """Confusion matrix for one model."""
    r = results[dropout_rate]
    return confusion_matrix(r["y_true"], r["y_pred"])


def classification_text(results: Dict[float, Dict], dropout_rate: float) -> str:
    """Per-class precision/recall/F1 report for one model."""
    r = results[dropout_rate]
    return classification_report(r["y_true"], r["y_pred"], digits=4)


def best_dropout(results: Dict[float, Dict]) -> float:
    """Return the dropout rate with the highest test accuracy."""
    return max(results, key=lambda rate: results[rate]["test_acc"])


def serialisable_summary(results: Dict[float, Dict]) -> Dict:
    """Strip the heavy/un-serialisable fields so results can be saved to JSON."""
    drop_keys = {"model", "y_true", "y_pred", "y_prob"}
    return {
        str(rate): {k: v for k, v in r.items() if k not in drop_keys}
        for rate, r in results.items()
    }

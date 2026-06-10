"""
End-to-end command-line runner for the dropout sensitivity study.

Reproduces the *entire* pipeline outside the notebook — useful for a clean,
headless run, for re-generating all figures, or for grading reproducibility::

    python run_experiments.py                 # full run with defaults
    python run_experiments.py --epochs 5      # quick smoke test
    python run_experiments.py --rates 0 0.5   # subset of dropout rates

All metrics are written to ``outputs/metrics/`` and all figures to
``outputs/graphs/`` and ``outputs/confusion_matrix/``.
"""

from __future__ import annotations

import argparse
import dataclasses
import os

# Force a non-interactive backend BEFORE anything imports pyplot. As a script we
# only want to *save* figures, never pop up blocking GUI windows (on macOS the
# default backend blocks until each window is manually closed).
import matplotlib
matplotlib.use("Agg")

from src import (
    CONFIG,
    ExperimentConfig,
    METRICS_DIR,
    build_comparison_table,
    ensure_dirs,
    evaluate_all,
    best_dropout,
    confusion_for,
    classification_text,
    describe_splits,
    load_mnist,
    run_all_experiments,
    save_json,
    serialisable_summary,
    set_global_seeds,
    visualize,
)
from src.robustness import evaluate_robustness, robustness_table


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Dropout sensitivity analysis runner")
    p.add_argument("--epochs", type=int, default=CONFIG.epochs)
    p.add_argument("--batch-size", type=int, default=CONFIG.batch_size)
    p.add_argument("--rates", type=float, nargs="+", default=list(CONFIG.dropout_rates),
                   help="Dropout rates to sweep (space separated).")
    p.add_argument("--seed", type=int, default=CONFIG.seed)
    p.add_argument("--no-robustness", action="store_true",
                   help="Skip the noisy-input robustness experiment.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Build a config that differs from the default ONLY by the CLI overrides.
    config = dataclasses.replace(
        CONFIG,
        epochs=args.epochs,
        batch_size=args.batch_size,
        dropout_rates=tuple(args.rates),
        seed=args.seed,
    )

    ensure_dirs()
    set_global_seeds(config)
    visualize.set_style()

    print("Loading MNIST ...")
    splits = load_mnist(config)
    print(describe_splits(splits), "\n")

    # ---- Train every model ------------------------------------------------ #
    results = run_all_experiments(splits, config, verbose=2)
    evaluate_all(results, splits, config)

    # ---- Headline table --------------------------------------------------- #
    table = build_comparison_table(results)
    print("\n" + "=" * 70)
    print("COMPARISON TABLE")
    print("=" * 70)
    print(table.to_string())

    table.to_csv(os.path.join(METRICS_DIR, "comparison_table.csv"))
    save_json(serialisable_summary(results),
              os.path.join(METRICS_DIR, "results_summary.json"))

    # ---- Figures ---------------------------------------------------------- #
    print("\nGenerating figures ...")
    visualize.plot_curves(results, "accuracy")
    visualize.plot_curves(results, "loss")
    visualize.plot_curves_grid(results)
    visualize.plot_accuracy_comparison(table)
    visualize.plot_generalization_gap(table)
    visualize.plot_convergence(table)

    best = best_dropout(results)
    print(f"\nBest dropout by test accuracy: {best}")
    print(classification_text(results, best))
    cm = confusion_for(results, best)
    visualize.plot_confusion(cm, best, normalize=False)
    visualize.plot_confusion(cm, best, normalize=True)
    visualize.plot_misclassified(results[best], splits)

    # ---- Bonus: robustness ------------------------------------------------ #
    if not args.no_robustness:
        print("\nEvaluating robustness to input noise ...")
        visualize.plot_noise_examples(splits)
        robustness = evaluate_robustness(results, splits, config)
        save_json(robustness, os.path.join(METRICS_DIR, "robustness.json"))
        robustness_table(robustness).to_csv(
            os.path.join(METRICS_DIR, "robustness_table.csv"))
        visualize.plot_robustness(robustness)

    print("\nDone. See the outputs/ directory for all artefacts.")


if __name__ == "__main__":
    main()

"""Model evaluation: compute metrics, generate comparison table, and save reports."""

from __future__ import annotations

import csv
import os
from typing import Any

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.utils import logger
from src.visualization import (
    plot_actual_vs_predicted,
    plot_feature_importance,
    plot_residuals,
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression evaluation metrics.

    Args:
        y_true: True target values.
        y_pred: Predicted values.

    Returns:
        Dictionary with R², MAE, MSE, RMSE.
    """
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def evaluate_models(
    trained: dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
    cv_scores: dict[str, float],
    feature_names: list[str],
    save_dir: str,
) -> dict[str, dict[str, float]]:
    """Evaluate all trained models on the test set and generate plots.

    Args:
        trained: Dictionary of trained models.
        X_test: Test features.
        y_test: Test targets.
        cv_scores: Cross-validation R² scores from training.
        feature_names: List of feature names.
        save_dir: Directory to save evaluation plots.

    Returns:
        Nested dictionary: {model_name: {metric: value}}.
    """
    logger.info("=" * 60)
    logger.info("MODEL EVALUATION")
    logger.info("=" * 60)

    results: dict[str, dict[str, float]] = {}

    for name, model in trained.items():
        logger.info("Evaluating %s...", name)
        y_pred = model.predict(X_test)
        metrics = compute_metrics(y_test, y_pred)
        metrics["CV_R2"] = cv_scores.get(name, float("nan"))
        results[name] = metrics

        for k, v in metrics.items():
            logger.info("  %s: %.4f", k, v)

        # Generate evaluation plots for each model
        plot_actual_vs_predicted(y_test, y_pred, save_dir, name)
        plot_residuals(y_test, y_pred, save_dir, name)

        # Feature importance (for tree-based models)
        if hasattr(model, "feature_importances_"):
            plot_feature_importance(
                feature_names, model.feature_importances_, save_dir, name
            )

    return results


def save_comparison_table(
    results: dict[str, dict[str, float]],
    save_dir: str,
) -> str:
    """Save model comparison table as CSV.

    Args:
        results: Nested dictionary of evaluation metrics.
        save_dir: Directory to save the report.

    Returns:
        Path to the saved CSV file.
    """
    filepath = os.path.join(save_dir, "model_comparison.csv")
    metrics_order = ["R2", "MAE", "MSE", "RMSE", "CV_R2"]

    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Model"] + metrics_order)
        for name in results:
            row = [name] + [f"{results[name].get(m, 'N/A'):.4f}" for m in metrics_order]
            writer.writerow(row)

    logger.info("Comparison table saved to %s", filepath)
    return filepath


def save_evaluation_report(
    results: dict[str, dict[str, float]],
    best_name: str,
    save_dir: str,
) -> str:
    """Save a formatted evaluation report as a text file.

    Args:
        results: Nested dictionary of evaluation metrics.
        best_name: Name of the best model.
        save_dir: Directory to save the report.

    Returns:
        Path to the saved report.
    """
    filepath = os.path.join(save_dir, "evaluation_report.txt")

    with open(filepath, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("CROP PRODUCTION PREDICTION - EVALUATION REPORT\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"Best Model: {best_name}\n\n")

        f.write(f"{'Model':<25} {'R²':>8} {'MAE':>12} {'RMSE':>12} {'CV R²':>8}\n")
        f.write("-" * 70 + "\n")
        for name, metrics in results.items():
            r2 = metrics.get("R2", float("nan"))
            mae = metrics.get("MAE", float("nan"))
            rmse = metrics.get("RMSE", float("nan"))
            cv = metrics.get("CV_R2", float("nan"))
            f.write(f"{name:<25} {r2:>8.4f} {mae:>12.2f} {rmse:>12.2f} {cv:>8.4f}\n")
        f.write("-" * 70 + "\n\n")

        f.write("Metrics Description:\n")
        f.write("  R²   - Coefficient of Determination (higher is better, max 1.0)\n")
        f.write("  MAE  - Mean Absolute Error (lower is better)\n")
        f.write("  RMSE - Root Mean Squared Error (lower is better)\n")
        f.write("  CV R²- Cross-Validation R² (robustness estimate)\n\n")

        f.write("Conclusion:\n")
        f.write(f"  The model '{best_name}' was selected as the best performer ")
        f.write(f"with a test R² of {results[best_name].get('R2', 0):.4f} ")
        f.write(f"and CV R² of {results[best_name].get('CV_R2', 0):.4f}.\n")

    logger.info("Evaluation report saved to %s", filepath)
    return filepath

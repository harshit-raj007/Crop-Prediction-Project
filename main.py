#!/usr/bin/env python3
"""Crop Production Prediction in India — Main Entry Point.

Orchestrates the full ML pipeline:
    1. Preprocessing (load, clean, encode, scale, split)
    2. EDA visualization
    3. Model training (5 algorithms)
    4. Evaluation & comparison
    5. Best model selection & saving
    6. Batch prediction on test set
    7. Interactive prediction mode (optional)

Usage:
    python main.py                    # Run full pipeline
    python main.py --predict          # Interactive prediction mode
    python main.py --help             # Show options
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils import ensure_directories, get_project_root, setup_logging, logger
from src.preprocess import preprocess_pipeline
from src.visualization import generate_eda_plots
from src.train import train_models, select_best_model, save_model
from src.evaluate import evaluate_models, save_comparison_table, save_evaluation_report
from src.predict import predict_batch, interactive_predict, load_artifacts
from src.pdf_report import generate_pdf


def main() -> None:
    """Run the complete crop production prediction pipeline."""
    parser = argparse.ArgumentParser(
        description="Crop Production Prediction in India — ML Pipeline"
    )
    parser.add_argument(
        "--predict", action="store_true",
        help="Run interactive prediction mode (requires trained model)"
    )
    parser.add_argument(
        "--skip-eda", action="store_true",
        help="Skip EDA visualizations (faster)"
    )
    parser.add_argument(
        "--data", type=str, default=None,
        help="Path to produce.csv (default: data/produce.csv)"
    )
    args = parser.parse_args()

    root = get_project_root()
    setup_logging(log_file=str(root / "outputs" / "reports" / "pipeline.log"))
    dirs = ensure_directories()

    data_path = args.data or str(root / "data" / "produce.csv")

    if args.predict:
        model_dir = dirs["models"]
        if not os.path.exists(os.path.join(model_dir, "best_model.pkl")):
            logger.error("No trained model found. Run the pipeline first (python main.py).")
            sys.exit(1)
        interactive_predict(model_dir)
        return

    start_time = time.time()

    # ==================================================================
    # Phase 1 & 2: Preprocessing
    # ==================================================================
    result = preprocess_pipeline(data_path)

    X_train = result["X_train"]
    X_test = result["X_test"]
    y_train = result["y_train"]
    y_test = result["y_test"]
    feature_cols = result["feature_cols"]
    df_processed = result["df_processed"]
    info = result["info"]

    # ==================================================================
    # Phase 3: EDA
    # ==================================================================
    if not args.skip_eda:
        generate_eda_plots(df_processed, dirs["graphs"])

    # ==================================================================
    # Phase 4: Model Training
    # ==================================================================
    trained, cv_scores = train_models(X_train, y_train)
    best_name, best_model = select_best_model(trained, cv_scores)

    # ==================================================================
    # Phase 5: Evaluation
    # ==================================================================
    results = evaluate_models(
        trained, X_test, y_test, cv_scores,
        feature_cols, dirs["graphs"]
    )

    # Save comparison table and report
    save_comparison_table(results, dirs["reports"])
    save_evaluation_report(results, best_name, dirs["reports"])

    # Generate PDF report
    generate_pdf(results, best_name, info, dirs)

    # ==================================================================
    # Phase 6: Save Best Model
    # ==================================================================
    save_model(best_model, dirs["models"], "best_model")

    # ==================================================================
    # Phase 7: Batch Predictions
    # ==================================================================
    logger.info("Generating predictions on test set...")
    y_pred_best = best_model.predict(X_test)

    # Save predictions CSV
    preds_path = os.path.join(dirs["predictions"], "test_predictions.csv")
    with open(preds_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Actual", "Predicted", "Residual"])
        for actual, pred in zip(y_test, y_pred_best):
            writer.writerow([actual, pred, actual - pred])

    logger.info("Test predictions saved to %s", preds_path)

    # Save dataset info
    info_path = os.path.join(dirs["reports"], "dataset_info.csv")
    with open(info_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "Value"])
        for k, v in info.items():
            writer.writerow([k, str(v)])

    # ==================================================================
    # Summary
    # ==================================================================
    elapsed = time.time() - start_time
    best_r2 = results[best_name]["R2"]
    best_mae = results[best_name]["MAE"]
    best_rmse = results[best_name]["RMSE"]

    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)
    logger.info("Best Model:       %s", best_name)
    logger.info("Test R² Score:    %.4f", best_r2)
    logger.info("Test MAE:         %.2f", best_mae)
    logger.info("Test RMSE:        %.2f", best_rmse)
    logger.info("Total Time:       %.2f seconds", elapsed)
    logger.info("Models saved to:  %s", dirs["models"])
    logger.info("Graphs saved to:  %s", dirs["graphs"])
    logger.info("Reports saved to: %s", dirs["reports"])

    print("\n" + "=" * 60)
    print("  CROP PRODUCTION PREDICTION — RESULTS")
    print("=" * 60)
    print(f"  Best Model:       {best_name}")
    print(f"  R² Score:         {best_r2:.4f}")
    print(f"  MAE:              {best_mae:,.2f}")
    print(f"  RMSE:             {best_rmse:,.2f}")
    print(f"  Time Elapsed:     {elapsed:.2f}s")
    print("=" * 60)
    print(f"\n  Run 'python main.py --predict' for interactive predictions.")


if __name__ == "__main__":
    main()

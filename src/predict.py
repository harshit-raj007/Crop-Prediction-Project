"""Prediction module: load saved model and make predictions from user input."""

from __future__ import annotations

import os
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.utils import logger
from src.preprocess import encode_categorical, scale_numerical


def load_artifacts(model_dir: str) -> dict[str, Any]:
    """Load saved model, encoders, scaler, and feature columns.

    Args:
        model_dir: Path to the models directory.

    Returns:
        Dictionary containing model, encoders, scaler, feature_cols.
    """
    artifacts: dict[str, Any] = {}
    artifacts["model"] = joblib.load(os.path.join(model_dir, "best_model.pkl"))
    artifacts["encoders"] = joblib.load(os.path.join(model_dir, "encoders.pkl"))
    artifacts["scaler"] = joblib.load(os.path.join(model_dir, "scaler.pkl"))
    artifacts["feature_cols"] = joblib.load(os.path.join(model_dir, "feature_cols.pkl"))
    logger.info("Loaded model and preprocessors from %s", model_dir)
    return artifacts


def predict_single(
    state_name: str,
    season: str,
    crop: str,
    crop_year: int,
    area: float,
    artifacts: dict[str, Any] | None = None,
    model_dir: str | None = None,
) -> float:
    """Predict crop production for a single input.

    Args:
        state_name: Name of the state (e.g., 'Uttar Pradesh').
        season: Growing season (e.g., 'Kharif', 'Rabi').
        crop: Crop name (e.g., 'Rice', 'Wheat').
        crop_year: Year of production.
        area: Cultivated area in hectares.
        artifacts: Pre-loaded artifacts dictionary.
        model_dir: Path to models directory (used if artifacts is None).

    Returns:
        Predicted production value.
    """
    if artifacts is None and model_dir is not None:
        artifacts = load_artifacts(model_dir)
    elif artifacts is None:
        raise ValueError("Either 'artifacts' or 'model_dir' must be provided.")

    model = artifacts["model"]
    encoders = artifacts["encoders"]
    scaler = artifacts["scaler"]
    feature_cols = artifacts["feature_cols"]

    # Build input DataFrame
    input_data: dict[str, Any] = {}
    for col in feature_cols:
        if col == "Crop_Year":
            input_data[col] = crop_year
        elif col == "Area":
            input_data[col] = area
        elif col == "State_Name":
            input_data[col] = state_name
        elif col == "Season":
            input_data[col] = season
        elif col == "Crop":
            input_data[col] = crop
        elif col == "District_Name":
            input_data[col] = "Unknown"

    df = pd.DataFrame([input_data])

    # Encode categoricals
    cat_cols = [c for c in feature_cols if c in encoders]
    df_encoded, _ = encode_categorical(df, cat_cols, encoders, fit=False)

    # Scale numericals
    num_cols = [c for c in feature_cols if c not in cat_cols and c != "Production"]
    df_scaled, _ = scale_numerical(df_encoded, num_cols, scaler, fit=False)

    # Predict
    X = df_scaled[feature_cols].values
    prediction = model.predict(X)[0]
    return float(prediction)


def predict_batch(
    input_csv: str,
    output_csv: str,
    artifacts: dict[str, Any] | None = None,
    model_dir: str | None = None,
) -> str:
    """Predict production for a batch of inputs from a CSV file.

    Args:
        input_csv: Path to CSV with columns matching features.
        output_csv: Path to save predictions.
        artifacts: Pre-loaded artifacts.
        model_dir: Path to models directory.

    Returns:
        Path to the output CSV file.
    """
    if artifacts is None and model_dir is not None:
        artifacts = load_artifacts(model_dir)
    elif artifacts is None:
        raise ValueError("Either 'artifacts' or 'model_dir' must be provided.")

    df_input = pd.read_csv(input_csv)
    logger.info("Loaded %d rows from %s", len(df_input), input_csv)

    predictions = []
    for _, row in df_input.iterrows():
        pred = predict_single(
            state_name=str(row.get("State_Name", "")),
            season=str(row.get("Season", "")),
            crop=str(row.get("Crop", "")),
            crop_year=int(row.get("Crop_Year", 0)),
            area=float(row.get("Area", 0.0)),
            artifacts=artifacts,
        )
        predictions.append(pred)

    df_input["Predicted_Production"] = predictions
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df_input.to_csv(output_csv, index=False)
    logger.info("Predictions saved to %s", output_csv)
    return output_csv


def interactive_predict(model_dir: str) -> None:
    """Run an interactive prediction session in the terminal.

    Args:
        model_dir: Path to the models directory.
    """
    artifacts = load_artifacts(model_dir)
    encoders = artifacts["encoders"]

    print("\n" + "=" * 50)
    print("  CROP PRODUCTION PREDICTION")
    print("=" * 50)

    # Show available options
    if "State_Name" in encoders:
        print("\nAvailable States:", ", ".join(list(encoders["State_Name"].classes_)[:10]),
              f"... ({len(encoders['State_Name'].classes_)} total)")
    if "Season" in encoders:
        print("Available Seasons:", ", ".join(encoders["Season"].classes_))
    if "Crop" in encoders:
        print("Available Crops:", ", ".join(list(encoders["Crop"].classes_)[:15]),
              f"... ({len(encoders['Crop'].classes_)} total)")

    print("\nEnter details (or 'quit' to exit):")
    while True:
        try:
            state = input("  State: ").strip()
            if state.lower() == "quit":
                break
            season = input("  Season: ").strip()
            if season.lower() == "quit":
                break
            crop = input("  Crop: ").strip()
            if crop.lower() == "quit":
                break
            year_str = input("  Year: ").strip()
            if year_str.lower() == "quit":
                break
            area_str = input("  Area (hectares): ").strip()
            if area_str.lower() == "quit":
                break

            year = int(year_str)
            area = float(area_str)

            pred = predict_single(state, season, crop, year, area, artifacts=artifacts)
            print(f"\n  >>> Predicted Production: {pred:,.2f}\n")
        except ValueError as e:
            print(f"  Error: Invalid input - {e}")
        except Exception as e:
            print(f"  Error: {e}")

    print("Exiting prediction module.\n")

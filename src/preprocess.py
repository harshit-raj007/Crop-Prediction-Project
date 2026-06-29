"""Data preprocessing: loading, cleaning, encoding, scaling, and splitting."""

from __future__ import annotations

import os
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.utils import ensure_directories, logger


def load_dataset(data_path: str) -> pd.DataFrame:
    """Load the CSV dataset and perform initial inspection.

    Args:
        data_path: Path to produce.csv.

    Returns:
        DataFrame with the raw dataset.
    """
    logger.info("Loading dataset from %s", data_path)
    df = pd.read_csv(data_path)

    logger.info("Dataset shape: %s", df.shape)
    logger.info("Columns: %s", list(df.columns))

    # Strip whitespace from string columns
    str_cols = df.select_dtypes(include=["object"]).columns
    for col in str_cols:
        df[col] = df[col].str.strip()

    return df


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Inspect the dataset and return key statistics.

    Args:
        df: Raw DataFrame.

    Returns:
        Dictionary with inspection results.
    """
    info: dict[str, Any] = {}
    info["rows"] = len(df)
    info["columns"] = len(df.columns)
    info["column_names"] = list(df.columns)
    info["dtypes"] = {c: str(df[c].dtype) for c in df.columns}
    info["missing"] = {c: int(df[c].isna().sum()) for c in df.columns}

    # Production empty strings
    prod_empty = (df["Production"].astype(str).str.strip() == "").sum()
    info["production_empty"] = int(prod_empty)

    # Duplicates
    info["duplicates"] = int(df.duplicated().sum())

    # Categorical columns
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    info["categorical_columns"] = [c for c in cat_cols if c != "Production"]
    info["categorical_unique"] = {c: int(df[c].nunique()) for c in info["categorical_columns"]}

    # Numerical columns
    info["numerical_columns"] = ["Crop_Year", "Area", "Production"]

    # Target
    info["target_column"] = "Production"

    # Problem type
    info["problem_type"] = "Regression"

    for key, val in info.items():
        logger.info("  %s: %s", key, val)

    return info


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the dataset: handle missing values and convert types.

    Args:
        df: Raw DataFrame.

    Returns:
        Cleaned DataFrame.
    """
    logger.info("Cleaning data...")
    initial_rows = len(df)

    # Drop rows with empty Production
    df["Production"] = pd.to_numeric(df["Production"], errors="coerce")
    df = df.dropna(subset=["Production"])
    dropped_empty = initial_rows - len(df)
    logger.info("  Dropped %d rows with missing Production", dropped_empty)

    # Convert Area to numeric
    df["Area"] = pd.to_numeric(df["Area"], errors="coerce")
    df = df.dropna(subset=["Area"])

    # Convert Crop_Year to int
    df["Crop_Year"] = pd.to_numeric(df["Crop_Year"], errors="coerce").astype(int)

    # Drop duplicates
    dupes = df.duplicated().sum()
    if dupes > 0:
        df = df.drop_duplicates()
        logger.info("  Dropped %d duplicate rows", dupes)
    else:
        logger.info("  No duplicate rows found")

    logger.info("  Cleaned shape: %s", df.shape)
    return df


def encode_categorical(
    df: pd.DataFrame,
    cat_cols: list[str],
    encoders: dict[str, LabelEncoder] | None = None,
    fit: bool = True,
) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    """Label-encode categorical columns.

    Args:
        df: DataFrame to encode.
        cat_cols: List of categorical column names.
        encoders: Existing encoders to use (when fit=False).
        fit: If True, fit new encoders; otherwise use existing ones.

    Returns:
        Tuple of (encoded DataFrame, dictionary of fitted encoders).
    """
    if encoders is None:
        encoders = {}

    df_encoded = df.copy()
    for col in cat_cols:
        if col not in df_encoded.columns:
            continue
        if fit:
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            known_classes = set(le.classes_)
            df_encoded[col] = df_encoded[col].astype(str).apply(
                lambda x: le.transform([x])[0] if x in known_classes else -1
            )
    return df_encoded, encoders


def scale_numerical(
    df: pd.DataFrame,
    num_cols: list[str],
    scaler: StandardScaler | None = None,
    fit: bool = True,
) -> tuple[pd.DataFrame, StandardScaler]:
    """Scale numerical columns using StandardScaler.

    Args:
        df: DataFrame to scale.
        num_cols: List of numerical column names.
        scaler: Existing scaler (when fit=False).
        fit: If True, fit new scaler; otherwise use existing.

    Returns:
        Tuple of (scaled DataFrame, fitted scaler).
    """
    if scaler is None:
        scaler = StandardScaler()

    df_scaled = df.copy()
    cols_to_scale = [c for c in num_cols if c in df_scaled.columns and c != "Production"]
    if cols_to_scale:
        if fit:
            df_scaled[cols_to_scale] = scaler.fit_transform(df_scaled[cols_to_scale].astype(float))
        else:
            df_scaled[cols_to_scale] = scaler.transform(df_scaled[cols_to_scale].astype(float))
    return df_scaled, scaler


def split_data(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split data into train and test sets.

    Args:
        df: DataFrame.
        target_col: Name of the target column.
        feature_cols: List of feature column names.
        test_size: Fraction for test set.
        random_state: Random seed.

    Returns:
        X_train, X_test, y_train, y_test arrays.
    """
    X = df[feature_cols].values
    y = df[target_col].values.ravel()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    logger.info("Train set: %s, Test set: %s", X_train.shape, X_test.shape)
    return X_train, X_test, y_train, y_test


def preprocess_pipeline(
    data_path: str,
    use_district: bool = False,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run the full preprocessing pipeline.

    Args:
        data_path: Path to produce.csv.
        use_district: Whether to include District_Name as a feature.
        test_size: Test split fraction.
        random_state: Random seed.

    Returns:
        Dictionary containing all processed data and fitted objects.
    """
    logger.info("=" * 60)
    logger.info("PREPROCESSING PIPELINE")
    logger.info("=" * 60)

    dirs = ensure_directories()

    # Load
    df = load_dataset(data_path)

    # Inspect
    info = inspect_dataset(df)

    # Clean
    df = clean_data(df)

    # Determine feature columns
    cat_cols = ["State_Name", "Season", "Crop"]
    if use_district:
        cat_cols.append("District_Name")
    num_cols = ["Crop_Year", "Area"]
    target_col = "Production"
    feature_cols = num_cols + cat_cols

    # Encode categoricals
    df, encoders = encode_categorical(df, cat_cols)

    # Scale numericals
    df, scaler = scale_numerical(df, num_cols)

    # Split
    X_train, X_test, y_train, y_test = split_data(
        df, target_col, feature_cols, test_size, random_state
    )

    # Save preprocessors
    model_dir = dirs["models"]
    joblib.dump(encoders, os.path.join(model_dir, "encoders.pkl"))
    joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))
    joblib.dump(feature_cols, os.path.join(model_dir, "feature_cols.pkl"))

    # Save a copy of the processed dataset for EDA
    df.to_csv(os.path.join(dirs["data"], "processed.csv"), index=False)

    logger.info("Preprocessing complete. Processors saved to %s", model_dir)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_cols": feature_cols,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "target_col": target_col,
        "encoders": encoders,
        "scaler": scaler,
        "df_processed": df,
        "info": info,
        "dirs": dirs,
    }

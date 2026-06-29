"""Model training: train multiple regressors and select the best model."""

from __future__ import annotations

import os
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score

from src.utils import logger


def _try_import_xgboost() -> Any | None:
    """Try to import XGBRegressor; return None if not installed."""
    try:
        from xgboost import XGBRegressor
        return XGBRegressor
    except ImportError:
        logger.warning("XGBoost not installed. Skipping XGBoost model.")
        return None


def get_models(random_state: int = 42) -> dict[str, Any]:
    """Build a dictionary of model instances.

    Args:
        random_state: Random seed for reproducibility.

    Returns:
        Dictionary mapping model names to model instances.
    """
    models: dict[str, Any] = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=random_state),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=15, random_state=random_state, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100, max_depth=5, learning_rate=0.1, random_state=random_state
        ),
    }

    XGBRegressor = _try_import_xgboost()
    if XGBRegressor is not None:
        models["XGBoost"] = XGBRegressor(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            random_state=random_state, verbosity=0,
        )

    return models


def train_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Train all models and compute cross-validation scores.

    Args:
        X_train: Training features.
        y_train: Training targets.
        random_state: Random seed.

    Returns:
        Tuple of (trained models dict, cv scores dict).
    """
    logger.info("=" * 60)
    logger.info("MODEL TRAINING")
    logger.info("=" * 60)

    models = get_models(random_state)
    trained = {}
    cv_scores = {}

    for name, model in models.items():
        logger.info("Training %s...", name)
        model.fit(X_train, y_train)
        trained[name] = model

        # Cross-validation (3-fold for speed)
        cv = cross_val_score(model, X_train, y_train, cv=3,
                             scoring="r2", n_jobs=-1)
        cv_scores[name] = float(cv.mean())
        logger.info("  %s CV R²: %.4f (±%.4f)", name, cv.mean(), cv.std())

    return trained, cv_scores


def select_best_model(
    trained: dict[str, Any], cv_scores: dict[str, float]
) -> tuple[str, Any]:
    """Select the best model based on cross-validation R² score.

    Args:
        trained: Dictionary of trained models.
        cv_scores: Dictionary of cross-validation scores.

    Returns:
        Tuple of (best model name, best model instance).
    """
    best_name = max(cv_scores, key=lambda k: cv_scores[k])
    best_model = trained[best_name]
    logger.info("Best model: %s (CV R² = %.4f)", best_name, cv_scores[best_name])
    return best_name, best_model


def save_model(model: Any, save_dir: str, model_name: str = "best_model") -> str:
    """Save the trained model to disk.

    Args:
        model: Trained model instance.
        save_dir: Directory to save the model.
        model_name: Filename prefix.

    Returns:
        Path to the saved model.
    """
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, f"{model_name}.pkl")
    joblib.dump(model, filepath)
    logger.info("Model saved to %s", filepath)
    return filepath

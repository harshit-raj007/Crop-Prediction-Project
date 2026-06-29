"""Visualization module for EDA and model evaluation plots."""

from __future__ import annotations

import os
from typing import Any

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils import logger

sns.set_style("whitegrid")
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 120, "savefig.bbox": "tight"})


def save_figure(fig: plt.Figure, filepath: str) -> None:
    """Save a matplotlib figure to disk and close it."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath)
    plt.close(fig)
    logger.info("  Saved: %s", filepath)


def plot_correlation_heatmap(df: pd.DataFrame, save_dir: str) -> None:
    """Generate and save a correlation heatmap of numerical columns.

    Args:
        df: DataFrame with numerical columns.
        save_dir: Directory to save the plot.
    """
    logger.info("Generating correlation heatmap...")
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, linewidths=0.5, ax=ax)
    ax.set_title("Correlation Heatmap of Numerical Features", fontsize=14, fontweight="bold")
    save_figure(fig, os.path.join(save_dir, "correlation_heatmap.png"))


def plot_distribution(df: pd.DataFrame, col: str, save_dir: str, log_scale: bool = True) -> None:
    """Plot the distribution of a column.

    Args:
        df: DataFrame.
        col: Column name to plot.
        save_dir: Directory to save the plot.
        log_scale: If True, use log scale for heavily skewed data.
    """
    logger.info("Generating distribution plot for %s...", col)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    data = df[col].dropna()

    if log_scale and data.min() > 0:
        log_data = np.log1p(data)
        axes[0].hist(log_data, bins=50, color="steelblue", edgecolor="white", alpha=0.8)
        axes[0].set_xlabel(f"log1p({col})")
        axes[0].set_title(f"Log-transformed Distribution of {col}")
    else:
        axes[0].hist(data, bins=50, color="steelblue", edgecolor="white", alpha=0.8)
        axes[0].set_xlabel(col)
        axes[0].set_title(f"Distribution of {col}")

    axes[0].set_ylabel("Frequency")

    axes[1].boxplot(data, vert=True, patch_artist=True,
                    boxprops=dict(facecolor="lightblue"))
    axes[1].set_ylabel(col)
    axes[1].set_title(f"Boxplot of {col}")

    fig.suptitle(f"{col} Distribution Analysis", fontsize=14, fontweight="bold")
    save_figure(fig, os.path.join(save_dir, f"distribution_{col.lower()}.png"))


def plot_production_by_crop(df: pd.DataFrame, save_dir: str, top_n: int = 15) -> None:
    """Bar chart of total production by crop (top N crops).

    Args:
        df: DataFrame.
        save_dir: Directory to save the plot.
        top_n: Number of top crops to display.
    """
    logger.info("Generating production by crop plot...")
    crop_prod = df.groupby("Crop")["Production"].sum().sort_values(ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(range(len(crop_prod)), crop_prod.values, color="forestgreen", edgecolor="white")
    ax.set_xticks(range(len(crop_prod)))
    ax.set_xticklabels(crop_prod.index, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Total Production")
    ax.set_title(f"Top {top_n} Crops by Total Production", fontsize=14, fontweight="bold")

    # Value labels on bars
    for bar, val in zip(bars, crop_prod.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{val:,.0f}", ha="center", va="bottom", fontsize=7, rotation=90)

    save_figure(fig, os.path.join(save_dir, "production_by_crop.png"))


def plot_production_by_state(df: pd.DataFrame, save_dir: str, top_n: int = 15) -> None:
    """Bar chart of total production by state (top N states).

    Args:
        df: DataFrame.
        save_dir: Directory to save the plot.
        top_n: Number of top states to display.
    """
    logger.info("Generating production by state plot...")
    state_prod = df.groupby("State_Name")["Production"].sum().sort_values(ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(range(len(state_prod)), state_prod.values, color="steelblue", edgecolor="white")
    ax.set_xticks(range(len(state_prod)))
    ax.set_xticklabels(state_prod.index, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Total Production")
    ax.set_title(f"Top {top_n} States by Total Production", fontsize=14, fontweight="bold")

    for bar, val in zip(bars, state_prod.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{val:,.0f}", ha="center", va="bottom", fontsize=7, rotation=90)

    save_figure(fig, os.path.join(save_dir, "production_by_state.png"))


def plot_production_trend(df: pd.DataFrame, save_dir: str) -> None:
    """Line plot of total production over years.

    Args:
        df: DataFrame.
        save_dir: Directory to save the plot.
    """
    logger.info("Generating production trend plot...")
    yearly = df.groupby("Crop_Year")["Production"].sum()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(yearly.index, yearly.values, marker="o", color="darkorange",
            linewidth=2, markersize=6)
    ax.fill_between(yearly.index, yearly.values, alpha=0.2, color="darkorange")
    ax.set_xlabel("Year")
    ax.set_ylabel("Total Production")
    ax.set_title("Total Crop Production Over Years", fontsize=14, fontweight="bold")
    ax.ticklabel_format(style="plain", axis="y")

    # Add value labels
    for x, y in zip(yearly.index, yearly.values):
        ax.annotate(f"{y:,.0f}", (x, y), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=7)

    save_figure(fig, os.path.join(save_dir, "production_trend.png"))


def plot_season_distribution(df: pd.DataFrame, save_dir: str) -> None:
    """Pie chart of production distribution by season.

    Args:
        df: DataFrame.
        save_dir: Directory to save the plot.
    """
    logger.info("Generating season distribution plot...")
    season_prod = df.groupby("Season")["Production"].sum().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(8, 8))
    colors = sns.color_palette("Set2", n_colors=len(season_prod))
    wedges, texts, autotexts = ax.pie(
        season_prod.values, labels=season_prod.index, autopct="%1.1f%%",
        colors=colors, startangle=140, pctdistance=0.85
    )
    for t in autotexts:
        t.set_fontsize(9)
    ax.set_title("Production Distribution by Season", fontsize=14, fontweight="bold")
    save_figure(fig, os.path.join(save_dir, "season_distribution.png"))


def plot_actual_vs_predicted(
    y_test: np.ndarray, y_pred: np.ndarray, save_dir: str, model_name: str = ""
) -> None:
    """Scatter plot of actual vs predicted values.

    Args:
        y_test: True target values.
        y_pred: Predicted values.
        save_dir: Directory to save the plot.
        model_name: Optional model name for the title.
    """
    logger.info("Generating actual vs predicted plot...")
    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(y_test, y_pred, alpha=0.3, s=5, color="steelblue", edgecolors="none")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", linewidth=2, label="Perfect Prediction")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Actual Production")
    ax.set_ylabel("Predicted Production")
    title = f"Actual vs Predicted Production{f' - {model_name}' if model_name else ''}"
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="upper left")
    ax.set_aspect("equal")

    save_figure(fig, os.path.join(save_dir,
        f"actual_vs_predicted{'_' + model_name.lower().replace(' ', '_') if model_name else ''}.png"))


def plot_residuals(
    y_test: np.ndarray, y_pred: np.ndarray, save_dir: str, model_name: str = ""
) -> None:
    """Residual plot: residuals vs predicted values.

    Args:
        y_test: True target values.
        y_pred: Predicted values.
        save_dir: Directory to save the plot.
        model_name: Optional model name.
    """
    logger.info("Generating residual plot...")
    residuals = y_test - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].scatter(y_pred, residuals, alpha=0.3, s=5, color="darkred", edgecolors="none")
    axes[0].axhline(y=0, color="black", linestyle="--", linewidth=1.5)
    axes[0].set_xlabel("Predicted Production")
    axes[0].set_ylabel("Residuals (Actual - Predicted)")
    axes[0].set_title(f"Residual Plot{f' - {model_name}' if model_name else ''}", fontweight="bold")

    axes[1].hist(residuals, bins=50, color="darkred", edgecolor="white", alpha=0.8)
    axes[1].axvline(x=0, color="black", linestyle="--", linewidth=1.5)
    axes[1].set_xlabel("Residuals")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Residual Distribution", fontweight="bold")

    fig.suptitle("Residual Analysis", fontsize=14, fontweight="bold")
    save_figure(fig, os.path.join(save_dir,
        f"residuals{'_' + model_name.lower().replace(' ', '_') if model_name else ''}.png"))


def plot_feature_importance(
    feature_names: list[str],
    importance_scores: np.ndarray,
    save_dir: str,
    model_name: str = "",
) -> None:
    """Bar chart of feature importance scores.

    Args:
        feature_names: List of feature names.
        importance_scores: Array of importance values.
        save_dir: Directory to save the plot.
        model_name: Optional model name.
    """
    logger.info("Generating feature importance plot...")
    indices = np.argsort(importance_scores)[::-1]
    top_n = min(20, len(feature_names))

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(
        range(top_n),
        importance_scores[indices][:top_n],
        color="teal",
        edgecolor="white",
    )
    ax.set_xticks(range(top_n))
    ax.set_xticklabels([feature_names[i] for i in indices[:top_n]],
                       rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Importance Score")
    ax.set_title(f"Feature Importance{f' - {model_name}' if model_name else ''}",
                 fontsize=14, fontweight="bold")

    for bar, val in zip(bars, importance_scores[indices][:top_n]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{val:.4f}", ha="center", va="bottom", fontsize=8, rotation=90)

    save_figure(fig, os.path.join(save_dir,
        f"feature_importance{'_' + model_name.lower().replace(' ', '_') if model_name else ''}.png"))


def generate_eda_plots(df: pd.DataFrame, save_dir: str) -> None:
    """Generate all EDA (Exploratory Data Analysis) plots.

    Args:
        df: Processed DataFrame.
        save_dir: Directory to save plots.
    """
    logger.info("=" * 60)
    logger.info("EXPLORATORY DATA ANALYSIS")
    logger.info("=" * 60)

    plot_correlation_heatmap(df, save_dir)
    plot_distribution(df, "Production", save_dir, log_scale=True)
    plot_distribution(df, "Area", save_dir, log_scale=True)
    plot_production_by_crop(df, save_dir)
    plot_production_by_state(df, save_dir)
    plot_production_trend(df, save_dir)
    plot_season_distribution(df, save_dir)

    logger.info("EDA plots saved to %s", save_dir)

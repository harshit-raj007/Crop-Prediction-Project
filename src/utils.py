"""Utility functions for logging, file paths, and configuration."""

import logging
import os
import sys
from pathlib import Path
from datetime import datetime


def setup_logging(log_file: str | None = None) -> logging.Logger:
    """Configure and return a logger with console and optional file output.

    Args:
        log_file: Optional path to a log file. If None, logs only to console.

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger("CropProduction")
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger


def get_project_root() -> Path:
    """Return the absolute path to the project root directory."""
    return Path(__file__).resolve().parent.parent


def ensure_directories() -> dict[str, str]:
    """Create all required output directories and return their paths.

    Returns:
        Dictionary mapping directory names to their absolute paths.
    """
    root = get_project_root()
    dirs = {
        "models": str(root / "models"),
        "graphs": str(root / "outputs" / "graphs"),
        "reports": str(root / "outputs" / "reports"),
        "predictions": str(root / "outputs" / "predictions"),
        "data": str(root / "data"),
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    return dirs


logger = setup_logging()

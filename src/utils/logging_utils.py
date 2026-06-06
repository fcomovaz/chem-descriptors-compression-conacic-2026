"""
Logging utilities for the pipeline.

This module provides functions to configure loggers with custom formatting,
supporting console output and writing logs to specific files while preventing
duplicate handler registerings.
"""

import logging
import sys
from pathlib import Path
from typing import Optional


def setup_logger(
    name: str = "pipeline",
    log_level: int = logging.INFO,
    log_file: Optional[Path] = None,
) -> logging.Logger:
    """
    Configure a logger with console output and an optional run-specific log file.

    Parameters
    ----------
    name : str
        The name of the logger.
    log_level : int
        The logging level to set (e.g. logging.INFO).
    log_file : Optional[Path]
        An optional path to a log file where logs should be saved.

    Returns
    -------
    logging.Logger
        The configured logger.
    """
    logger = logging.getLogger(name)
    logger.setLevel(log_level)

    # Prevent duplicating handlers if setup_logger is called multiple times
    if logger.handlers:
        logger.handlers.clear()

    # Formatter with timestamp, level, filename/line, and message
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s [%(name)s:%(filename)s:%(lineno)d] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console stream handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(log_level)
    logger.addHandler(console_handler)

    # Optional file handler
    if log_file is not None:
        log_file_path = Path(log_file)
        # Ensure containing directory exists
        log_file_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.setLevel(log_level)
        logger.addHandler(file_handler)

    # Ensure log propagation is disabled if needed to avoid parent double logging
    logger.propagate = False

    return logger

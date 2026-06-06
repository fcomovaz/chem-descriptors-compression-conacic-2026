"""
Data loading utilities.

This module loads raw descriptor and endpoint files from data/raw.
It does not perform preprocessing, splitting, scaling, or dimensionality reduction.

Expected input files:
- data/raw/molecules_descriptors.csv
- data/raw/molecules_endpoints.csv
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import pandas as pd

from src.config.paths import DESCRIPTORS_FILE, ENDPOINTS_FILE
from src.config.experiment_config import SMILES_COLUMN

logger = logging.getLogger(__name__)


def validate_file_exists(file_path: Path) -> None:
    """
    Validate that a file exists.

    Parameters
    ----------
    file_path:
        Path to validate.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")


def load_csv(file_path: Path) -> pd.DataFrame:
    """
    Load a CSV file.

    Parameters
    ----------
    file_path:
        CSV file path.

    Returns
    -------
    pd.DataFrame
        Loaded dataframe.
    """
    validate_file_exists(file_path)

    logger.info("Loading CSV file: %s", file_path)
    df = pd.read_csv(file_path)

    logger.info("Loaded shape: %s", df.shape)
    return df


def load_descriptors(
    descriptors_file: Path = DESCRIPTORS_FILE,
) -> pd.DataFrame:
    """
    Load molecular descriptor dataframe.

    Parameters
    ----------
    descriptors_file:
        Path to descriptor CSV file.

    Returns
    -------
    pd.DataFrame
        Descriptor dataframe.
    """
    descriptors = load_csv(descriptors_file)

    logger.info("Descriptor columns: %d", len(descriptors.columns))

    if SMILES_COLUMN not in descriptors.columns:
        logger.warning(
            "Configured SMILES column '%s' was not found in descriptors.",
            SMILES_COLUMN,
        )

    return descriptors


def load_endpoints(
    endpoints_file: Path = ENDPOINTS_FILE,
) -> pd.DataFrame:
    """
    Load molecular endpoint dataframe.

    Parameters
    ----------
    endpoints_file:
        Path to endpoint CSV file.

    Returns
    -------
    pd.DataFrame
        Endpoint dataframe.
    """
    endpoints = load_csv(endpoints_file)

    logger.info("Endpoint columns: %d", len(endpoints.columns))

    if SMILES_COLUMN not in endpoints.columns:
        logger.warning(
            "Configured SMILES column '%s' was not found in endpoints.",
            SMILES_COLUMN,
        )

    return endpoints


def load_raw_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load raw descriptors and endpoints.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        descriptors, endpoints
    """
    logger.info("Loading raw data.")

    descriptors = load_descriptors()
    endpoints = load_endpoints()

    logger.info("Raw descriptors shape: %s", descriptors.shape)
    logger.info("Raw endpoints shape: %s", endpoints.shape)

    return descriptors, endpoints
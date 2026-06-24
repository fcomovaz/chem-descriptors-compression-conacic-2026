"""
Data loading utilities for visualization scripts.

Provides functions to load metrics, tolerance analysis, and descriptor data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from src.config.paths import METRICS_DIR, RAW_DIR as RAW_DATA_DIR


def load_metrics() -> pd.DataFrame:
    """
    Load summary_metrics_long.csv.

    Returns
    -------
    pd.DataFrame
        Metrics data with columns: method, target_column, n_components, rmse_mean, etc.
    """
    return pd.read_csv(METRICS_DIR / "summary_metrics_long.csv")


def load_tolerance() -> pd.DataFrame:
    """
    Load tolerance_analysis.csv.

    Returns
    -------
    pd.DataFrame
        Tolerance data with columns: acceptable_strict, rmse_increase_pct, etc.
    """
    return pd.read_csv(METRICS_DIR / "tolerance_analysis.csv")


def load_descriptors() -> tuple[pd.DataFrame, list[str]]:
    """
    Load molecules_descriptors.csv.

    Returns
    -------
    Tuple[pd.DataFrame, List[str]]
        Full dataframe and list of numeric feature column names.
    """
    desc = pd.read_csv(RAW_DATA_DIR / "molecules_descriptors.csv")
    non_feature = ["SMILES"]
    feature_cols = [c for c in desc.columns if c not in non_feature]
    return desc, feature_cols


def prepare_descriptor_matrix(
    desc: pd.DataFrame,
    feature_cols: list[str],
    max_samples: int = 5000,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load and impute descriptor matrix, optionally subsample.

    Parameters
    ----------
    desc:
        Full descriptors dataframe.
    feature_cols:
        Numeric feature column names.
    max_samples:
        Maximum number of samples (subsample if larger).
    random_state:
        Random seed for subsampling.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Imputed feature matrix and indices of selected rows.
    """
    X = desc[feature_cols].values.astype(float)
    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X)

    if X_imputed.shape[0] > max_samples:
        idx = np.random.RandomState(random_state).choice(
            X_imputed.shape[0], max_samples, replace=False
        )
        X_imputed = X_imputed[idx]
    else:
        idx = np.arange(X_imputed.shape[0])

    return X_imputed, idx

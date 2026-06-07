"""
Preprocessing utilities for RDKit molecular descriptors.

This module implements leakage-safe preprocessing steps:

1. Separate metadata columns such as SMILES.
2. Remove zero-variance descriptor columns using training data only.
3. Apply signed log1p transformation.
4. Standardize descriptors using training data only.
5. Reuse fitted preprocessing objects to transform validation/test data.

Important:
- This module must not fit anything on the full dataset before splitting.
- Any fitted transformation must be learned from training data only.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config.experiment_config import (
    APPLY_SIGNED_LOG1P,
    APPLY_STANDARD_SCALING,
    REMOVE_ZERO_VARIANCE,
    SMILES_COLUMN,
)

logger = logging.getLogger(__name__)


@dataclass
class PreprocessingArtifacts:
    """
    Stores fitted preprocessing artifacts.

    Attributes
    ----------
    selected_feature_columns:
        Descriptor columns retained after zero-variance filtering.
    removed_zero_variance_columns:
        Descriptor columns removed because they had zero variance in train data.
    scaler:
        Fitted StandardScaler. None if standard scaling is disabled.
    smiles_column:
        Name of the SMILES column, if present.
    """

    selected_feature_columns: List[str]
    removed_zero_variance_columns: List[str]
    scaler: Optional[StandardScaler]
    smiles_column: Optional[str] = SMILES_COLUMN


def signed_log1p_array(values: np.ndarray) -> np.ndarray:
    """
    Apply signed log1p transformation.

    Formula:
        sign(x) * log1p(abs(x))

    This compresses large magnitudes while preserving sign.

    Parameters
    ----------
    values:
        Numeric array.

    Returns
    -------
    np.ndarray
        Transformed numeric array.
    """
    return np.sign(values) * np.log1p(np.abs(values))


def get_numeric_descriptor_columns(
    df: pd.DataFrame,
    smiles_column: str = SMILES_COLUMN,
    exclude_columns: Optional[List[str]] = None,
) -> List[str]:
    """
    Identify numeric descriptor columns.

    Parameters
    ----------
    df:
        Input dataframe.
    smiles_column:
        Name of the SMILES column.
    exclude_columns:
        Additional columns to exclude.

    Returns
    -------
    List[str]
        Numeric descriptor columns.
    """
    if exclude_columns is None:
        exclude_columns = []

    columns_to_exclude = set(exclude_columns)

    if smiles_column in df.columns:
        columns_to_exclude.add(smiles_column)

    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()

    descriptor_columns = [
        col for col in numeric_columns if col not in columns_to_exclude
    ]

    return descriptor_columns


# def remove_zero_variance_train_only(
#     X_train: pd.DataFrame,
#     feature_columns: List[str],
# ) -> Tuple[List[str], List[str]]:
#     """
#     Detect zero-variance columns using training data only.

#     Parameters
#     ----------
#     X_train:
#         Training descriptor dataframe.
#     feature_columns:
#         Candidate descriptor columns.

#     Returns
#     -------
#     Tuple[List[str], List[str]]
#         selected_columns, removed_columns
#     """
#     variances = X_train[feature_columns].var(axis=0, ddof=0)

#     removed_columns = variances[variances == 0.0].index.tolist()
#     selected_columns = [col for col in feature_columns if col not in removed_columns]

#     logger.info("Zero-variance filtering completed.")
#     logger.info("Initial feature count: %d", len(feature_columns))
#     logger.info("Removed zero-variance columns: %d", len(removed_columns))
#     logger.info("Selected feature count: %d", len(selected_columns))

#     if removed_columns:
#         logger.info("Removed columns: %s", removed_columns)

#     return selected_columns, removed_columns


def remove_zero_variance_train_only(
    X_train: pd.DataFrame,
    feature_columns: List[str],
) -> Tuple[List[str], List[str]]:
    """
    Detect zero-variance columns using training data only.

    This implementation avoids variance computation to prevent numerical
    overflow when raw descriptor values contain extremely large magnitudes.

    Parameters
    ----------
    X_train:
        Training descriptor dataframe.
    feature_columns:
        Candidate descriptor columns.

    Returns
    -------
    Tuple[List[str], List[str]]
        selected_columns, removed_columns
    """
    if not feature_columns:
        raise ValueError("feature_columns is empty. Cannot apply zero-variance filtering.")

    logger.info("Starting zero-variance filtering using unique-value counts.")
    logger.info("Initial feature count: %d", len(feature_columns))

    # Use nunique instead of variance to avoid overflow with very large raw values.
    unique_counts = X_train[feature_columns].nunique(dropna=False)

    removed_columns = unique_counts[unique_counts <= 1].index.tolist()
    selected_columns = [col for col in feature_columns if col not in removed_columns]

    logger.info("Zero-variance filtering completed.")
    logger.info("Removed zero-variance columns: %d", len(removed_columns))
    logger.info("Selected feature count: %d", len(selected_columns))

    if removed_columns:
        logger.info("Removed columns: %s", removed_columns)

    return selected_columns, removed_columns

def fit_preprocessor(
    X_train_raw: pd.DataFrame,
    smiles_column: str = SMILES_COLUMN,
    exclude_columns: Optional[List[str]] = None,
) -> PreprocessingArtifacts:
    """
    Fit preprocessing artifacts using training data only.

    This function:
    - identifies descriptor columns,
    - removes zero-variance columns if enabled,
    - applies signed log1p if enabled,
    - fits StandardScaler if enabled.

    Parameters
    ----------
    X_train_raw:
        Raw training dataframe containing descriptor columns.
    smiles_column:
        Name of the SMILES column.
    exclude_columns:
        Additional columns to exclude from descriptors.

    Returns
    -------
    PreprocessingArtifacts
        Fitted preprocessing artifacts.
    """
    logger.info("Fitting preprocessing pipeline on training data only.")
    logger.info("Raw train shape: %s", X_train_raw.shape)

    feature_columns = get_numeric_descriptor_columns(
        df=X_train_raw,
        smiles_column=smiles_column,
        exclude_columns=exclude_columns,
    )

    logger.info("Detected numeric descriptor columns: %d", len(feature_columns))

    if REMOVE_ZERO_VARIANCE:
        selected_columns, removed_columns = remove_zero_variance_train_only(
            X_train=X_train_raw,
            feature_columns=feature_columns,
        )
    else:
        selected_columns = feature_columns
        removed_columns = []
        logger.info("Zero-variance filtering disabled.")

    X_train_numeric = X_train_raw[selected_columns].copy()
    X_train_values = X_train_numeric.to_numpy(dtype=np.float64)

    if APPLY_SIGNED_LOG1P:
        logger.info("Applying signed log1p transformation before scaling.")
        X_train_values = signed_log1p_array(X_train_values)
    else:
        logger.info("signed log1p transformation disabled.")

    scaler = None

    if APPLY_STANDARD_SCALING:
        logger.info("Fitting StandardScaler on training data.")
        scaler = StandardScaler()
        scaler.fit(X_train_values)
    else:
        logger.info("Standard scaling disabled.")

    artifacts = PreprocessingArtifacts(
        selected_feature_columns=selected_columns,
        removed_zero_variance_columns=removed_columns,
        scaler=scaler,
        smiles_column=smiles_column,
    )

    logger.info("Preprocessing pipeline fitted successfully.")
    logger.info("Final feature count: %d", len(selected_columns))

    return artifacts


def transform_with_preprocessor(
    X_raw: pd.DataFrame,
    artifacts: PreprocessingArtifacts,
) -> pd.DataFrame:
    """
    Transform data using fitted preprocessing artifacts.

    This function does not fit anything.

    Parameters
    ----------
    X_raw:
        Raw dataframe to transform.
    artifacts:
        Fitted preprocessing artifacts.

    Returns
    -------
    pd.DataFrame
        Transformed descriptor dataframe.
    """
    logger.info("Transforming data with fitted preprocessing artifacts.")
    logger.info("Input shape: %s", X_raw.shape)

    selected_columns = artifacts.selected_feature_columns

    missing_columns = [col for col in selected_columns if col not in X_raw.columns]

    if missing_columns:
        raise ValueError(
            "Input data is missing required descriptor columns: "
            f"{missing_columns}"
        )

    X_values = X_raw[selected_columns].copy().to_numpy(dtype=np.float64)

    if APPLY_SIGNED_LOG1P:
        X_values = signed_log1p_array(X_values)

    if APPLY_STANDARD_SCALING:
        if artifacts.scaler is None:
            raise ValueError(
                "Standard scaling is enabled, but no fitted scaler was provided."
            )
        X_values = artifacts.scaler.transform(X_values)

    X_processed = pd.DataFrame(
        X_values,
        columns=selected_columns,
        index=X_raw.index,
    )

    logger.info("Transformation completed.")
    logger.info("Output shape: %s", X_processed.shape)

    return X_processed


def fit_transform_preprocessor(
    X_train_raw: pd.DataFrame,
    smiles_column: str = SMILES_COLUMN,
    exclude_columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, PreprocessingArtifacts]:
    """
    Fit preprocessing on train data and transform train data.

    Parameters
    ----------
    X_train_raw:
        Raw training dataframe.
    smiles_column:
        Name of the SMILES column.
    exclude_columns:
        Additional columns to exclude.

    Returns
    -------
    Tuple[pd.DataFrame, PreprocessingArtifacts]
        Processed train dataframe and fitted artifacts.
    """
    artifacts = fit_preprocessor(
        X_train_raw=X_train_raw,
        smiles_column=smiles_column,
        exclude_columns=exclude_columns,
    )

    X_train_processed = transform_with_preprocessor(
        X_raw=X_train_raw,
        artifacts=artifacts,
    )

    return X_train_processed, artifacts


def preprocess_train_test_split(
    X_train_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    smiles_column: str = SMILES_COLUMN,
    exclude_columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, PreprocessingArtifacts]:
    """
    Leakage-safe preprocessing for one train/test split.

    Fits preprocessing only on X_train_raw and applies the fitted
    transformations to X_test_raw.

    Parameters
    ----------
    X_train_raw:
        Raw training descriptor dataframe.
    X_test_raw:
        Raw test descriptor dataframe.
    smiles_column:
        Name of the SMILES column.
    exclude_columns:
        Additional columns to exclude.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame, PreprocessingArtifacts]
        X_train_processed, X_test_processed, fitted artifacts.
    """
    logger.info("Starting leakage-safe preprocessing for train/test split.")

    X_train_processed, artifacts = fit_transform_preprocessor(
        X_train_raw=X_train_raw,
        smiles_column=smiles_column,
        exclude_columns=exclude_columns,
    )

    X_test_processed = transform_with_preprocessor(
        X_raw=X_test_raw,
        artifacts=artifacts,
    )

    logger.info("Train/test preprocessing completed.")
    logger.info("Processed train shape: %s", X_train_processed.shape)
    logger.info("Processed test shape: %s", X_test_processed.shape)

    return X_train_processed, X_test_processed, artifacts


def validate_no_missing_or_infinite_values(
    X: pd.DataFrame,
    name: str = "X",
) -> None:
    """
    Validate that a processed dataframe contains no NaN or infinite values.

    Parameters
    ----------
    X:
        Dataframe to validate.
    name:
        Name used for error messages.

    Raises
    ------
    ValueError
        If missing or infinite values are detected.
    """
    if X.isna().any().any():
        missing_count = int(X.isna().sum().sum())
        raise ValueError(f"{name} contains {missing_count} missing values.")

    values = X.to_numpy(dtype=np.float64)

    if not np.isfinite(values).all():
        invalid_count = int((~np.isfinite(values)).sum())
        raise ValueError(f"{name} contains {invalid_count} infinite values.")

    logger.info("%s passed missing/infinite validation.", name)


def preprocess_and_validate_train_test_split(
    X_train_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    smiles_column: str = SMILES_COLUMN,
    exclude_columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, PreprocessingArtifacts]:
    """
    Preprocess train/test split and validate output.

    This is the recommended function for model pipelines.

    Parameters
    ----------
    X_train_raw:
        Raw training descriptor dataframe.
    X_test_raw:
        Raw test descriptor dataframe.
    smiles_column:
        Name of the SMILES column.
    exclude_columns:
        Additional columns to exclude.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame, PreprocessingArtifacts]
        X_train_processed, X_test_processed, fitted artifacts.
    """
    X_train_processed, X_test_processed, artifacts = preprocess_train_test_split(
        X_train_raw=X_train_raw,
        X_test_raw=X_test_raw,
        smiles_column=smiles_column,
        exclude_columns=exclude_columns,
    )

    validate_no_missing_or_infinite_values(X_train_processed, "X_train_processed")
    validate_no_missing_or_infinite_values(X_test_processed, "X_test_processed")

    return X_train_processed, X_test_processed, artifacts
"""
Endpoint selection and dataset alignment utilities.

This module selects one endpoint column, aligns descriptors and endpoints,
and returns the raw feature matrix X and target vector y.

Important:
- This module does not preprocess descriptors.
- This module does not remove zero-variance features.
- This module does not scale data.
- This module does not split data.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import pandas as pd

from src.config.experiment_config import TARGET_COLUMN, SMILES_COLUMN

logger = logging.getLogger(__name__)


def validate_target_column(
    endpoints: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
) -> None:
    """
    Validate that target column exists.

    Parameters
    ----------
    endpoints:
        Endpoint dataframe.
    target_column:
        Target endpoint column.

    Raises
    ------
    ValueError
        If target column does not exist.
    """
    if target_column not in endpoints.columns:
        available_columns = endpoints.columns.tolist()
        raise ValueError(
            f"Target column '{target_column}' not found in endpoints. "
            f"Available columns: {available_columns}"
        )


def align_by_smiles(
    descriptors: pd.DataFrame,
    endpoints: pd.DataFrame,
    smiles_column: str = SMILES_COLUMN,
) -> pd.DataFrame:
    """
    Align descriptors and endpoints using the SMILES column.

    Parameters
    ----------
    descriptors:
        Descriptor dataframe.
    endpoints:
        Endpoint dataframe.
    smiles_column:
        Name of the SMILES column.

    Returns
    -------
    pd.DataFrame
        Merged dataframe.
    """
    if smiles_column not in descriptors.columns:
        raise ValueError(
            f"SMILES column '{smiles_column}' not found in descriptors."
        )

    if smiles_column not in endpoints.columns:
        raise ValueError(
            f"SMILES column '{smiles_column}' not found in endpoints."
        )

    logger.info("Aligning descriptors and endpoints using column: %s", smiles_column)

    merged = descriptors.merge(
        endpoints,
        on=smiles_column,
        how="inner",
        suffixes=("", "_endpoint"),
    )

    logger.info("Merged shape after SMILES alignment: %s", merged.shape)

    if merged.empty:
        raise ValueError(
            "Merged dataframe is empty. Check whether SMILES values match "
            "between descriptors and endpoints."
        )

    return merged


def align_by_index(
    descriptors: pd.DataFrame,
    endpoints: pd.DataFrame,
) -> pd.DataFrame:
    """
    Align descriptors and endpoints by row index.

    This fallback should only be used when both files have the same row order
    and same number of rows.

    Parameters
    ----------
    descriptors:
        Descriptor dataframe.
    endpoints:
        Endpoint dataframe.

    Returns
    -------
    pd.DataFrame
        Concatenated dataframe.
    """
    if len(descriptors) != len(endpoints):
        raise ValueError(
            "Cannot align by index because descriptors and endpoints have "
            f"different lengths: {len(descriptors)} vs {len(endpoints)}"
        )

    logger.warning(
        "Aligning descriptors and endpoints by index. "
        "This assumes both files have identical row order."
    )

    endpoints_without_duplicate_columns = endpoints.drop(
        columns=[col for col in endpoints.columns if col in descriptors.columns],
        errors="ignore",
    )

    merged = pd.concat(
        [
            descriptors.reset_index(drop=True),
            endpoints_without_duplicate_columns.reset_index(drop=True),
        ],
        axis=1,
    )

    logger.info("Merged shape after index alignment: %s", merged.shape)
    return merged


def select_endpoint_dataset(
    descriptors: pd.DataFrame,
    endpoints: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    smiles_column: str = SMILES_COLUMN,
    allow_index_alignment: bool = True,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Select target endpoint and return aligned X and y.

    Parameters
    ----------
    descriptors:
        Raw descriptor dataframe.
    endpoints:
        Raw endpoint dataframe.
    target_column:
        Target endpoint column.
    smiles_column:
        Name of the SMILES column.
    allow_index_alignment:
        Whether to allow fallback alignment by index if SMILES alignment is
        not possible.

    Returns
    -------
    Tuple[pd.DataFrame, pd.Series]
        X_raw, y
    """
    logger.info("Selecting endpoint: %s", target_column)

    validate_target_column(endpoints, target_column)

    descriptors_has_smiles = smiles_column in descriptors.columns
    endpoints_has_smiles = smiles_column in endpoints.columns

    if descriptors_has_smiles and endpoints_has_smiles:
        merged = align_by_smiles(
            descriptors=descriptors,
            endpoints=endpoints,
            smiles_column=smiles_column,
        )
    elif allow_index_alignment:
        merged = align_by_index(
            descriptors=descriptors,
            endpoints=endpoints,
        )
    else:
        raise ValueError(
            "Cannot align data. SMILES column missing in at least one file, "
            "and index alignment is disabled."
        )

    if target_column not in merged.columns:
        raise ValueError(
            f"Target column '{target_column}' not found after alignment."
        )

    before_drop = len(merged)

    merged = merged.dropna(subset=[target_column]).copy()

    after_drop = len(merged)
    dropped_rows = before_drop - after_drop

    logger.info("Rows before dropping missing target: %d", before_drop)
    logger.info("Rows after dropping missing target: %d", after_drop)
    logger.info("Dropped rows due to missing target: %d", dropped_rows)

    y = merged[target_column].astype(float)

    columns_to_remove = [target_column]

    # Remove endpoint columns from X to avoid leakage.
    endpoint_columns = [
        col for col in endpoints.columns
        if col in merged.columns and col != smiles_column
    ]

    columns_to_remove.extend(endpoint_columns)

    # Keep descriptors only, including SMILES if available.
    X_raw = merged.drop(columns=columns_to_remove, errors="ignore")

    logger.info("Selected X_raw shape: %s", X_raw.shape)
    logger.info("Selected y shape: %s", y.shape)

    if X_raw.empty:
        raise ValueError("X_raw is empty after endpoint selection.")

    if y.empty:
        raise ValueError("y is empty after endpoint selection.")

    return X_raw, y


def select_default_endpoint_dataset(
    descriptors: pd.DataFrame,
    endpoints: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Select the default endpoint configured in experiment_config.py.

    Parameters
    ----------
    descriptors:
        Raw descriptor dataframe.
    endpoints:
        Raw endpoint dataframe.

    Returns
    -------
    Tuple[pd.DataFrame, pd.Series]
        X_raw, y
    """
    return select_endpoint_dataset(
        descriptors=descriptors,
        endpoints=endpoints,
        target_column=TARGET_COLUMN,
        smiles_column=SMILES_COLUMN,
    )
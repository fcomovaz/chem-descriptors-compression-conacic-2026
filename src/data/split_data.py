"""
Cross-validation split utilities.

This module creates leakage-safe split indices.

Important:
- Splitting must happen before preprocessing.
- Preprocessing must be fitted only on train indices.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Generator, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold, train_test_split

from src.config.experiment_config import CV_N_REPEATS, CV_N_SPLITS, RANDOM_SEED
from src.config.paths import SPLITS_DIR

logger = logging.getLogger(__name__)

SplitTuple = Tuple[int, int, np.ndarray, np.ndarray]


def create_repeated_kfold(
    n_splits: int = CV_N_SPLITS,
    n_repeats: int = CV_N_REPEATS,
    random_state: int = RANDOM_SEED,
) -> RepeatedKFold:
    """
    Create a RepeatedKFold splitter.

    Parameters
    ----------
    n_splits:
        Number of folds.
    n_repeats:
        Number of repeats.
    random_state:
        Random seed.

    Returns
    -------
    RepeatedKFold
        Configured splitter.
    """
    logger.info(
        "Creating RepeatedKFold with n_splits=%d, n_repeats=%d, random_state=%d",
        n_splits,
        n_repeats,
        random_state,
    )

    return RepeatedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state,
    )


def iter_repeated_kfold_splits(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = CV_N_SPLITS,
    n_repeats: int = CV_N_REPEATS,
    random_state: int = RANDOM_SEED,
) -> Generator[SplitTuple, None, None]:
    """
    Yield repeated K-Fold splits.

    Parameters
    ----------
    X:
        Feature dataframe.
    y:
        Target series.
    n_splits:
        Number of folds.
    n_repeats:
        Number of repeats.
    random_state:
        Random seed.

    Yields
    ------
    SplitTuple
        repeat_idx, fold_idx, train_indices, test_indices
    """
    if len(X) != len(y):
        raise ValueError(
            f"X and y length mismatch: len(X)={len(X)}, len(y)={len(y)}"
        )

    splitter = create_repeated_kfold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state,
    )

    split_number = 0

    for train_indices, test_indices in splitter.split(X, y):
        repeat_idx = split_number // n_splits
        fold_idx = split_number % n_splits

        logger.info(
            "Generated split repeat=%d fold=%d train=%d test=%d",
            repeat_idx,
            fold_idx,
            len(train_indices),
            len(test_indices),
        )

        yield repeat_idx, fold_idx, train_indices, test_indices

        split_number += 1


def get_train_test_from_indices(
    X: pd.DataFrame,
    y: pd.Series,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Get train/test dataframes and series using positional indices.

    Parameters
    ----------
    X:
        Feature dataframe.
    y:
        Target series.
    train_indices:
        Positional train indices.
    test_indices:
        Positional test indices.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]
        X_train, X_test, y_train, y_test
    """
    X_train = X.iloc[train_indices].copy()
    X_test = X.iloc[test_indices].copy()

    y_train = y.iloc[train_indices].copy()
    y_test = y.iloc[test_indices].copy()

    logger.info("X_train shape: %s", X_train.shape)
    logger.info("X_test shape: %s", X_test.shape)
    logger.info("y_train shape: %s", y_train.shape)
    logger.info("y_test shape: %s", y_test.shape)

    return X_train, X_test, y_train, y_test


def build_split_manifest(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = CV_N_SPLITS,
    n_repeats: int = CV_N_REPEATS,
    random_state: int = RANDOM_SEED,
) -> List[dict]:
    """
    Build a split manifest as a list of dictionaries.

    Parameters
    ----------
    X:
        Feature dataframe.
    y:
        Target series.
    n_splits:
        Number of folds.
    n_repeats:
        Number of repeats.
    random_state:
        Random seed.

    Returns
    -------
    List[dict]
        Split manifest.
    """
    manifest = []

    for repeat_idx, fold_idx, train_indices, test_indices in iter_repeated_kfold_splits(
        X=X,
        y=y,
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state,
    ):
        manifest.append(
            {
                "repeat": int(repeat_idx),
                "fold": int(fold_idx),
                "train_indices": train_indices.astype(int).tolist(),
                "test_indices": test_indices.astype(int).tolist(),
                "n_train": int(len(train_indices)),
                "n_test": int(len(test_indices)),
            }
        )

    logger.info("Built split manifest with %d splits.", len(manifest))
    return manifest


def save_split_manifest(
    manifest: List[dict],
    output_path: Optional[Path] = None,
) -> Path:
    """
    Save split manifest as JSON.

    Parameters
    ----------
    manifest:
        Split manifest.
    output_path:
        Output JSON path.

    Returns
    -------
    Path
        Saved file path.
    """
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    if output_path is None:
        output_path = SPLITS_DIR / "repeated_kfold_splits.json"

    logger.info("Saving split manifest to: %s", output_path)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return output_path


def load_split_manifest(
    input_path: Optional[Path] = None,
) -> List[dict]:
    """
    Load split manifest from JSON.

    Parameters
    ----------
    input_path:
        Input JSON path.

    Returns
    -------
    List[dict]
        Loaded split manifest.
    """
    if input_path is None:
        input_path = SPLITS_DIR / "repeated_kfold_splits.json"

    if not input_path.exists():
        raise FileNotFoundError(f"Split manifest not found: {input_path}")

    logger.info("Loading split manifest from: %s", input_path)

    with input_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    logger.info("Loaded split manifest with %d splits.", len(manifest))
    return manifest


def create_holdout_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Create a simple holdout split.

    This is optional and mainly useful for quick smoke tests.
    The main experiment should use RepeatedKFold.

    Parameters
    ----------
    X:
        Feature dataframe.
    y:
        Target series.
    test_size:
        Fraction used for testing.
    random_state:
        Random seed.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]
        X_train, X_test, y_train, y_test
    """
    logger.info(
        "Creating holdout split with test_size=%s, random_state=%d",
        test_size,
        random_state,
    )

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )
"""
Base utility functions for dimensionality reduction methods.
"""

import logging
import re
from typing import Any, Dict, Optional
import numpy as np
import pandas as pd

logger = logging.getLogger("pipeline.dimensionality_reduction")


def validate_n_components(n_components: int, n_features: int) -> None:
    """
    Validate that the requested latent dimension is valid for a given feature matrix.

    Parameters
    ----------
    n_components : int
        The requested number of components.
    n_features : int
        The total number of original features.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If inputs are not positive, n_components is not an integer, or n_components exceeds n_features.
    """
    if not isinstance(n_components, int):
        raise ValueError(
            f"n_components must be an integer, got type {type(n_components).__name__}."
        )
    if n_components <= 0:
        raise ValueError(
            f"n_components must be a positive integer, got {n_components}."
        )
    if not isinstance(n_features, int):
        raise ValueError(
            f"n_features must be an integer, got type {type(n_features).__name__}."
        )
    if n_features <= 0:
        raise ValueError(
            f"n_features must be a positive integer, got {n_features}."
        )
    if n_components > n_features:
        raise ValueError(
            f"n_components ({n_components}) cannot exceed n_features ({n_features})."
        )
    return None


def get_compression_ratio(n_components: int, original_dim: int) -> float:
    """
    Calculate the compression ratio (n_components / original_dim).

    Parameters
    ----------
    n_components : int
        The reduced number of components.
    original_dim : int
        The original dimension.

    Returns
    -------
    float
        The compression ratio.
    """
    if not isinstance(n_components, int):
        raise ValueError(
            f"n_components must be an integer, got type {type(n_components).__name__}."
        )
    if n_components <= 0:
        raise ValueError(
            f"n_components must be a positive integer, got {n_components}."
        )
    if not isinstance(original_dim, int):
        raise ValueError(
            f"original_dim must be an integer, got type {type(original_dim).__name__}."
        )
    if original_dim <= 0:
        raise ValueError(
            f"original_dim must be a positive integer, got {original_dim}."
        )

    return float(n_components / original_dim)


def get_compression_percentage(n_components: int, original_dim: int) -> float:
    """
    Calculate the compression percentage (100 * n_components / original_dim).

    Parameters
    ----------
    n_components : int
        The reduced number of components.
    original_dim : int
        The original dimension.

    Returns
    -------
    float
        The compression percentage.
    """
    return 100.0 * get_compression_ratio(n_components, original_dim)


def build_representation_name(
    method_name: str, n_components: Optional[int] = None
) -> str:
    """
    Build a stable representation name from the method name and optional components.

    Parameters
    ----------
    method_name : str
        The name of the dimensionality reduction or baseline method.
    n_components : Optional[int]
        The optional number of components.

    Returns
    -------
    str
        The stable representation name.
    """
    if not isinstance(method_name, str) or not method_name.strip():
        raise ValueError("method_name must be a non-empty string.")

    # Normalize method name
    normalized = method_name.lower().strip()
    # Replace spaces and hyphens with underscores
    normalized = re.sub(r"[\s\-]+", "_", normalized)
    # Collapse repeated underscores
    normalized = re.sub(r"_+", "_", normalized)

    if n_components is None:
        return normalized

    if not isinstance(n_components, int):
        raise ValueError(
            f"n_components must be an integer, got type {type(n_components).__name__}."
        )

    return f"{normalized}_{int(n_components)}"


def embedding_to_dataframe(
    embedding: Any, prefix: str, index: Optional[Any] = None
) -> pd.DataFrame:
    """
    Convert a 2D embedding array into a pandas DataFrame with formatted column names.

    Parameters
    ----------
    embedding : Any
        A 2D array-like embedding.
    prefix : str
        The column prefix name (e.g. "pca").
    index : Optional[Any]
        Optional index to preserve in the resulting DataFrame.

    Returns
    -------
    pd.DataFrame
        The constructed pandas DataFrame.
    """
    arr = np.asarray(embedding)

    if arr.ndim != 2:
        raise ValueError(
            f"embedding must be 2-dimensional, got shape {arr.shape}."
        )

    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("prefix must be a non-empty string.")

    _, n_components = arr.shape
    columns = [f"{prefix}_{i:03d}" for i in range(1, n_components + 1)]

    return pd.DataFrame(arr, columns=columns, index=index)


def validate_embedding_shape(
    embedding: Any,
    expected_rows: Optional[int] = None,
    expected_components: Optional[int] = None,
) -> None:
    """
    Validate that the embedding has the expected 2D shape.

    Parameters
    ----------
    embedding : Any
        The embedding array or matrix.
    expected_rows : Optional[int]
        Expected number of rows (samples).
    expected_components : Optional[int]
        Expected number of columns (latent components).

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If embedding is not 2D, or shape does not match expected values.
    """
    arr = np.asarray(embedding)
    if arr.ndim != 2:
        raise ValueError(
            f"embedding must be 2-dimensional, got shape {arr.shape}."
        )

    if expected_rows is not None:
        if arr.shape[0] != expected_rows:
            raise ValueError(
                f"Expected {expected_rows} rows, but embedding has {arr.shape[0]}."
            )

    if expected_components is not None:
        if arr.shape[1] != expected_components:
            raise ValueError(
                f"Expected {expected_components} columns, but embedding has {arr.shape[1]}."
            )

    return None


def build_dr_metadata(
    method_name: str,
    n_components: int,
    original_dim: int,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build JSON-serializable metadata for a representation.

    Parameters
    ----------
    method_name : str
        The dimensionality reduction method name.
    n_components : int
        The number of components.
    original_dim : int
        The original dimensionality before reduction.
    extra_metadata : Optional[Dict[str, Any]]
        Optional extra metadata fields to include.

    Returns
    -------
    Dict[str, Any]
        A plain dictionary with JSON-serializable values.
    """
    # norm_method = method_name.lower().strip()
    norm_method = build_representation_name(method_name) 
    ratio = get_compression_ratio(n_components, original_dim)
    pct = get_compression_percentage(n_components, original_dim)

    metadata = {
        "method": norm_method,
        "n_components": int(n_components),
        "original_dim": int(original_dim),
        "compression_ratio": float(ratio),
        "compression_percentage": float(pct),
    }

    if extra_metadata:
        metadata.update(extra_metadata)

    return metadata

"""
Input/Output utilities for safe loading and saving of artifacts.
"""

import json
import pickle
from pathlib import Path
from typing import Any, Union
import pandas as pd


def ensure_dir(path: Union[str, Path]) -> Path:
    """
    Ensure the directory containing the given path exists.

    Parameters
    ----------
    path : Union[str, Path]
        The folder or file path.

    Returns
    -------
    Path
        The verified Path directory.
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(data: Any, path: Union[str, Path], overwrite: bool = False) -> None:
    """
    Save data to a JSON file.

    Parameters
    ----------
    data : Any
        The data to serialize.
    path : Union[str, Path]
        The destination path.
    overwrite : bool
        If False, raises FileExistsError if the file already exists.
    """
    p = Path(path)
    if not overwrite and p.exists():
        raise FileExistsError(f"File already exists and overwrite is False: {p}")
    ensure_dir(p.parent)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def load_json(path: Union[str, Path]) -> Any:
    """
    Load data from a JSON file.
    """
    p = Path(path)
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def save_csv(
    df: pd.DataFrame, path: Union[str, Path], overwrite: bool = False, **kwargs
) -> None:
    """
    Save a DataFrame to a CSV file.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to save.
    path : Union[str, Path]
        The destination path.
    overwrite : bool
        If False, raises FileExistsError if the file already exists.
    """
    p = Path(path)
    if not overwrite and p.exists():
        raise FileExistsError(f"File already exists and overwrite is False: {p}")
    ensure_dir(p.parent)
    # Default index=False if not specified in kwargs
    if "index" not in kwargs:
        kwargs["index"] = False
    df.to_csv(p, **kwargs)


def load_csv(path: Union[str, Path], **kwargs) -> pd.DataFrame:
    """
    Load a DataFrame from a CSV file.
    """
    p = Path(path)
    return pd.read_csv(p, **kwargs)


def save_pickle(obj: Any, path: Union[str, Path], overwrite: bool = False) -> None:
    """
    Save an object to a pickle file.
    """
    p = Path(path)
    if not overwrite and p.exists():
        raise FileExistsError(f"File already exists and overwrite is False: {p}")
    ensure_dir(p.parent)
    with open(p, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: Union[str, Path]) -> Any:
    """
    Load an object from a pickle file.
    """
    p = Path(path)
    with open(p, "rb") as f:
        return pickle.load(f)


# Optional joblib support
try:
    import joblib
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False


def save_joblib(obj: Any, path: Union[str, Path], overwrite: bool = False) -> None:
    """
    Save an object using joblib (falls back to pickle if joblib is not installed).
    """
    p = Path(path)
    if not overwrite and p.exists():
        raise FileExistsError(f"File already exists and overwrite is False: {p}")
    ensure_dir(p.parent)
    if HAS_JOBLIB:
        joblib.dump(obj, p)
    else:
        # Fallback to pickle
        with open(p, "wb") as f:
            pickle.dump(obj, f)


def load_joblib(path: Union[str, Path]) -> Any:
    """
    Load an object using joblib (falls back to pickle if joblib is not installed).
    """
    p = Path(path)
    if HAS_JOBLIB:
        return joblib.load(p)
    else:
        with open(p, "rb") as f:
            return pickle.load(p)

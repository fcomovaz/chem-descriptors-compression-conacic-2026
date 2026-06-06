"""
Registry utilities for managing experiment runs and tracking global metrics.
"""

import datetime
import json
from pathlib import Path
from typing import Any, Dict, Optional
import pandas as pd

from src.config.paths import METRICS_DIR, RUNS_DIR


def create_run_id(method_name: str) -> str:
    """
    Create a unique run ID using the current timestamp and method name.

    Parameters
    ----------
    method_name : str
        The name of the dimensionality reduction or baseline method.

    Returns
    -------
    str
        A unique run ID string in the format YYYYMMDD_HHMMSS_method_name.
    """
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    # Clean the method name to be filename-safe
    clean_method = "".join(
        [c if c.isalnum() or c in "-_" else "_" for c in method_name]
    )
    return f"{timestamp}_{clean_method}"


def init_run_dir(run_id: str) -> Path:
    """
    Create the run directory under outputs/runs/<run_id> if it doesn't exist.

    Parameters
    ----------
    run_id : str
        The unique run ID.

    Returns
    -------
    Path
        The path to the initialized run directory.
    """
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def register_run(
    run_id: str,
    method_name: str,
    metrics: Dict[str, Any],
    config: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Save run metadata to the run directory and append/update the global registry CSV.

    Parameters
    ----------
    run_id : str
        The unique run ID.
    method_name : str
        Name of the method (e.g. original, pca, umap, autoencoder).
    metrics : Dict[str, Any]
        Dictionary of computed metrics (e.g. RMSE, MAE, R2).
    config : Optional[Dict[str, Any]]
        Configuration parameters used for the run.
    metadata : Optional[Dict[str, Any]]
        Optional extra key-value pairs to store (e.g. description, author).
    """
    run_dir = init_run_dir(run_id)

    # Compile registry record
    record = {
        "run_id": run_id,
        "method": method_name,
        "timestamp": datetime.datetime.now().isoformat(),
    }

    # Flatten configurations to include in the record
    if config:
        for k, v in config.items():
            if not isinstance(v, (dict, list)):
                record[f"config_{k}"] = v

    # Prefix and add metrics
    for k, v in metrics.items():
        record[f"metric_{k}"] = v

    # Add extra metadata
    if metadata:
        for k, v in metadata.items():
            record[k] = v

    # 1. Save detailed run metadata json in run directory
    meta_file = run_dir / "metadata.json"
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=4)

    # 2. Append/update global registry CSV under outputs/metrics/experiment_registry.csv
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    registry_file = METRICS_DIR / "experiment_registry.csv"

    new_df = pd.DataFrame([record])
    if registry_file.exists():
        try:
            registry_df = pd.read_csv(registry_file)
            # Remove existing run ID entry if it exists to avoid duplication on re-run
            if "run_id" in registry_df.columns:
                registry_df = registry_df[registry_df["run_id"] != run_id]
            registry_df = pd.concat([registry_df, new_df], ignore_index=True)
        except Exception:
            # Fallback in case of read error (e.g. corrupted file)
            registry_df = new_df
    else:
        registry_df = new_df

    registry_df.to_csv(registry_file, index=False)

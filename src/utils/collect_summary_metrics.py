"""
Collect summary_metrics.json files from outputs/runs/<run_id>/ into one CSV.

This script creates a long-format table suitable for notebook post-processing
and plotting.

Recommended location in the repository:
    scripts/collect_summary_metrics.py

Run from project root:
    python scripts/collect_summary_metrics.py

Optional:
    python scripts/collect_summary_metrics.py --output outputs/metrics/summary_metrics_long.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

try:
    from src.config.paths import RUNS_DIR, METRICS_DIR
except ImportError:
    # Fallback when run outside package context, assuming project root.
    RUNS_DIR = Path("outputs/runs")
    METRICS_DIR = Path("outputs/metrics")


def load_json_if_exists(path: Path) -> Dict[str, Any]:
    """Load a JSON file if it exists, otherwise return an empty dictionary."""
    if not path.exists():
        return {}

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def is_original_summary(summary: Dict[str, Any]) -> bool:
    """
    Detect original_run.py summary format.

    Original summaries are flat dictionaries containing keys like:
    rmse_mean, mae_mean, r2_mean.
    """
    return (
        isinstance(summary, dict)
        and "rmse_mean" in summary
        and "mae_mean" in summary
        and "r2_mean" in summary
    )


def is_nested_summary(summary: Dict[str, Any]) -> bool:
    """
    Detect PCA/UMAP/SVD/Autoencoder summary format.

    Nested summaries look like:
        {
            "2": {"n_components": 2, "rmse_mean": ...},
            "4": {"n_components": 4, "rmse_mean": ...}
        }

    or:
        {
            "denoising_ae128": {
                "ae_type": "denoising",
                "n_components": 128,
                ...
            }
        }
    """
    if not isinstance(summary, dict) or not summary:
        return False

    return all(isinstance(value, dict) for value in summary.values())


def normalize_method(config: Dict[str, Any], metadata: Dict[str, Any], run_id: str) -> str:
    """Resolve a readable method name from config, metadata, or run_id."""
    config_method = config.get("method")

    if config_method:
        method = str(config_method)

        if method == "autoencoder":
            # Prefer explicit AE type from metadata/config/run name when available.
            ae_type = (
                metadata.get("best_ae_type")
                or metadata.get("metric_best_ae_type")
                or config.get("ae_type")
                or config.get("ae_types")
            )

            if isinstance(ae_type, list):
                if len(ae_type) == 1:
                    return f"autoencoder_{ae_type[0]}"
                return "autoencoder"

            if isinstance(ae_type, str) and ae_type:
                return f"autoencoder_{ae_type}"

            # Fallback from run_id.
            for candidate in ["mlp", "denoising", "sparse", "residual", "regularized"]:
                if f"ae_{candidate}" in run_id or f"ae-{candidate}" in run_id:
                    return f"autoencoder_{candidate}"

            return "autoencoder"

        return method

    metadata_method = metadata.get("method")
    if metadata_method:
        return str(metadata_method)

    # Final fallback from run_id.
    run_id_lower = run_id.lower()
    if "pca" in run_id_lower:
        return "pca"
    if "umap" in run_id_lower:
        return "umap"
    if "svd" in run_id_lower:
        return "svd"
    if "autoencoder" in run_id_lower or "ae_" in run_id_lower or "ae-" in run_id_lower:
        return "autoencoder"
    if "original" in run_id_lower:
        return "original"

    return "unknown"


def build_base_row(run_dir: Path) -> Dict[str, Any]:
    """Build common metadata row from run directory, config.json, and metadata.json."""
    run_id = run_dir.name
    config = load_json_if_exists(run_dir / "config.json")
    metadata = load_json_if_exists(run_dir / "metadata.json")

    method = normalize_method(config=config, metadata=metadata, run_id=run_id)

    row: Dict[str, Any] = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "method": method,
        "config_method": config.get("method"),
        "target_column": config.get("target_column"),
        "smiles_column": config.get("smiles_column"),
        "run_name": config.get("run_name") or metadata.get("run_name"),
        "cv_n_splits": config.get("cv_n_splits"),
        "cv_n_repeats": config.get("cv_n_repeats"),
        "random_seed": config.get("random_seed"),
        "save_predictions": config.get("save_predictions"),
        "folds_completed": metadata.get("folds_completed"),
        "max_folds": metadata.get("max_folds"),
    }

    optional_config_keys = [
        "components_grid",
        "umap_n_neighbors",
        "umap_min_dist",
        "umap_metric",
        "transformer",
        "epochs",
        "batch_size",
        "early_stopping_patience",
        "learning_rate",
        "ae_types",
    ]

    for key in optional_config_keys:
        if key in config:
            row[f"config_{key}"] = config[key]

    return row


def flatten_original_summary(run_dir: Path, summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flatten original_run.py summary into one row."""
    base_row = build_base_row(run_dir)

    row = {
        **base_row,
        "summary_key": "original",
        "ae_type": None,
        "n_components": None,
    }

    row.update(summary)
    return [row]


def flatten_nested_summary(run_dir: Path, summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flatten nested PCA/UMAP/SVD/Autoencoder summaries into long format."""
    base_row = build_base_row(run_dir)
    rows: List[Dict[str, Any]] = []

    for summary_key, record in summary.items():
        row = {
            **base_row,
            "summary_key": summary_key,
        }

        row.update(record)

        # Ensure common fields exist even if some summaries omit them.
        row.setdefault("n_components", record.get("n_components"))
        row.setdefault("ae_type", record.get("ae_type"))

        rows.append(row)

    return rows


def collect_summary_metrics(runs_dir: Path) -> pd.DataFrame:
    """Collect all summary_metrics.json files under runs_dir into a DataFrame."""
    if not runs_dir.exists():
        raise FileNotFoundError(f"Runs directory does not exist: {runs_dir}")

    all_rows: List[Dict[str, Any]] = []

    run_dirs = sorted(
        [path for path in runs_dir.iterdir() if path.is_dir()],
        key=lambda path: path.name,
    )

    for run_dir in run_dirs:
        summary_path = run_dir / "summary_metrics.json"

        if not summary_path.exists():
            print(f"Skipping {run_dir.name}: summary_metrics.json not found")
            continue

        summary = load_json_if_exists(summary_path)

        if is_original_summary(summary):
            rows = flatten_original_summary(run_dir=run_dir, summary=summary)
        elif is_nested_summary(summary):
            rows = flatten_nested_summary(run_dir=run_dir, summary=summary)
        else:
            print(f"Skipping {run_dir.name}: unrecognized summary format")
            continue

        all_rows.extend(rows)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)

    preferred_columns = [
        "run_id",
        "method",
        "config_method",
        "target_column",
        "run_name",
        "summary_key",
        "ae_type",
        "n_components",
        "rmse_mean",
        "rmse_std",
        "mae_mean",
        "mae_std",
        "r2_mean",
        "r2_std",
        "compression_ratio",
        "compression_percentage",
        "fit_time_mean",
        "fit_time_std",
        "predict_time_mean",
        "predict_time_std",
        "total_time_mean",
        "total_time_std",
    ]

    existing_preferred = [col for col in preferred_columns if col in df.columns]
    remaining_columns = [col for col in df.columns if col not in existing_preferred]

    return df[existing_preferred + remaining_columns]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Collect summary_metrics.json files from outputs/runs into one CSV."
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=RUNS_DIR,
        help="Directory containing run folders. Default: outputs/runs",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=METRICS_DIR / "summary_metrics_long.csv",
        help="Output CSV path. Default: outputs/metrics/summary_metrics_long.csv",
    )
    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    args = parse_args()

    df = collect_summary_metrics(runs_dir=args.runs_dir)

    if df.empty:
        print("No summary metrics were collected.")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    print(f"Collected rows:    {len(df)}")
    print(f"Collected columns: {len(df.columns)}")
    print(f"Saved to:          {args.output}")

    # print("\nPreview:")
    # print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()


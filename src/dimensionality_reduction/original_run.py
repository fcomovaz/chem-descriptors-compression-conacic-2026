"""
Original descriptor baseline experiment script.

This script evaluates XGBoost regression on the preprocessed original RDKit
molecular descriptor space without applying any dimensionality reduction.

It is the reference template for PCA, UMAP, and Autoencoder run scripts.

Usage
-----
Full experiment (4 folds x 2 repeats):
    python -m src.dimensionality_reduction.original_run

Quick smoke test (first 2 folds):
    python -m src.dimensionality_reduction.original_run --max-folds 2

Save per-fold predictions:
    python -m src.dimensionality_reduction.original_run --save-predictions

Add a custom name suffix to the run ID:
    python -m src.dimensionality_reduction.original_run --run-name mytest
"""

from __future__ import annotations

import argparse
import logging
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.config.experiment_config import (
    CV_N_REPEATS,
    CV_N_SPLITS,
    METRICS,
    RANDOM_SEED,
    SAVE_PREDICTIONS,
    TRACK_TIMING,
    XGBOOST_PARAMS,
    TARGET_COLUMN,
    SMILES_COLUMN,
)
from src.config.paths import RUNS_DIR, ensure_directories
from src.data.load_data import load_raw_data
from src.data.preprocessing import preprocess_and_validate_train_test_split
from src.data.select_endpoint import select_default_endpoint_dataset
from src.data.split_data import get_train_test_from_indices, iter_repeated_kfold_splits
from src.dimensionality_reduction.base import (
    build_dr_metadata,
    build_representation_name,
    get_compression_percentage,
    get_compression_ratio,
)
from src.modeling.evaluation import metrics_to_dataframe, summarize_metrics
from src.modeling.xgboost_train import train_predict_evaluate
from src.utils.io_utils import save_csv, save_json
from src.utils.logging_utils import setup_logger
from src.utils.reproducibility import set_seeds
from src.utils.run_registry import create_run_id, init_run_dir, register_run

METHOD_NAME = "original"

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration builder
# ---------------------------------------------------------------------------


def build_original_run_config(run_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Build the run configuration dictionary from experiment_config.py values.

    Parameters
    ----------
    run_name:
        Optional suffix appended to metadata for identification.

    Returns
    -------
    Dict[str, Any]
        JSON-serializable configuration dictionary.
    """
    config: Dict[str, Any] = {
        "method": METHOD_NAME,
        "target_column": TARGET_COLUMN,
        "smiles_column": SMILES_COLUMN,
        "cv_n_splits": CV_N_SPLITS,
        "cv_n_repeats": CV_N_REPEATS,
        "random_seed": RANDOM_SEED,
        "metrics": METRICS,
        "xgboost_params": XGBOOST_PARAMS,
        "track_timing": TRACK_TIMING,
        "save_predictions": SAVE_PREDICTIONS,
    }
    if run_name:
        config["run_name"] = run_name
    return config


# ---------------------------------------------------------------------------
# Single fold execution
# ---------------------------------------------------------------------------


def run_single_fold(
    X_raw: pd.DataFrame,
    y: pd.Series,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    repeat_idx: int,
    fold_idx: int,
    run_id: str,
    save_predictions: bool = False,
    run_dir: Optional[Path] = None,
    run_logger: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    """
    Execute one CV fold for the original descriptor baseline.

    Parameters
    ----------
    X_raw:
        Full raw feature matrix (pre-split).
    y:
        Full target vector (pre-split).
    train_indices:
        Positional train indices from the CV splitter.
    test_indices:
        Positional test indices from the CV splitter.
    repeat_idx:
        Current repeat index (0-based).
    fold_idx:
        Current fold index (0-based).
    run_id:
        Unique run identifier.
    save_predictions:
        Whether to save per-fold predictions to disk.
    run_dir:
        Path to the run output directory.

    Returns
    -------
    Dict[str, Any]
        Per-fold result dictionary.
    """
    # fold_logger = run_logger or logger
    logger = run_logger or logger

    logger.info(
        "--- Repeat %d | Fold %d ---", repeat_idx, fold_idx
    )

    # 1. Split
    X_train_raw, X_test_raw, y_train, y_test = get_train_test_from_indices(
        X=X_raw,
        y=y,
        train_indices=train_indices,
        test_indices=test_indices,
    )
    logger.info(
        "Split sizes: train=%d, test=%d", len(y_train), len(y_test)
    )

    # 2. Leakage-safe preprocessing (fit on train only)
    X_train_processed, X_test_processed, prep_artifacts = (
        preprocess_and_validate_train_test_split(
            X_train_raw=X_train_raw,
            X_test_raw=X_test_raw,
        )
    )

    logger.info("Processed train shape: %s", X_train_processed.shape)
    logger.info("Processed test shape: %s", X_test_processed.shape)
    logger.info("Selected descriptor features: %d", len(prep_artifacts.selected_feature_columns))
    logger.info("Removed zero-variance features: %d", len(prep_artifacts.removed_zero_variance_columns))

    if prep_artifacts.removed_zero_variance_columns:
        logger.info(
            "Removed zero-variance columns: %s",
            prep_artifacts.removed_zero_variance_columns,
        )



    n_features = X_train_processed.shape[1]
    logger.info("Processed feature dimension: %d", n_features)

    # 3. Original representation: use processed descriptors directly
    X_train_repr = X_train_processed.to_numpy(dtype=np.float64)
    X_test_repr = X_test_processed.to_numpy(dtype=np.float64)

    # 4. Train, predict, evaluate
    model, predictions, metrics, timings = train_predict_evaluate(
        X_train=X_train_repr,
        y_train=y_train.to_numpy(dtype=np.float64),
        X_test=X_test_repr,
        y_test=y_test.to_numpy(dtype=np.float64),
    )

    logger.info(
        "Fold metrics: %s",
        {k: f"{v:.4f}" for k, v in metrics.items()},
    )

    # 5. Compression metadata (ratio = 1.0 for original)
    compression_ratio = get_compression_ratio(n_features, n_features)
    compression_pct = get_compression_percentage(n_features, n_features)
    representation_name = build_representation_name(METHOD_NAME)

    # 6. Collect fold record
    fold_record: Dict[str, Any] = {
        "run_id": run_id,
        "method": METHOD_NAME,
        "representation": representation_name,
        "repeat": int(repeat_idx),
        "fold": int(fold_idx),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "n_features": int(n_features),
        "n_components": int(n_features),
        "compression_ratio": float(compression_ratio),
        "compression_percentage": float(compression_pct),
    }

    # Add evaluation metrics
    for metric_name, metric_value in metrics.items():
        fold_record[metric_name] = float(metric_value)

    # Add timing values
    fold_record["fit_time"] = float(timings.get("fit_time", 0.0))
    fold_record["predict_time"] = float(timings.get("predict_time", 0.0))
    fold_record["total_time"] = float(timings.get("total_time", 0.0))

    # 7. Optional: save per-fold predictions
    if save_predictions and run_dir is not None:
        pred_df = pd.DataFrame(
            {
                "y_true": y_test.to_numpy(dtype=np.float64),
                "y_pred": predictions,
                "repeat": repeat_idx,
                "fold": fold_idx,
            }
        )
        pred_path = run_dir / f"predictions_repeat{repeat_idx}_fold{fold_idx}.csv"
        save_csv(pred_df, pred_path, overwrite=False)
        logger.info("Predictions saved to: %s", pred_path)

    return fold_record


# ---------------------------------------------------------------------------
# Results aggregation
# ---------------------------------------------------------------------------


def aggregate_fold_results(
    fold_results: List[Dict[str, Any]],
) -> Dict[str, float]:
    """
    Aggregate per-fold results into summary statistics.

    Computes mean and standard deviation for numeric metric and timing columns.

    Parameters
    ----------
    fold_results:
        List of per-fold result dictionaries.

    Returns
    -------
    Dict[str, float]
        Summary dictionary with ``_mean`` and ``_std`` suffixed keys.
    """
    # Columns to aggregate (exclude string/identifier fields)
    excluded_keys = {"run_id", "method", "representation"}

    numeric_keys = [
        k for k in fold_results[0].keys()
        if k not in excluded_keys and isinstance(fold_results[0][k], (int, float))
    ]

    summary: Dict[str, float] = {}
    for key in numeric_keys:
        values = [r[key] for r in fold_results if key in r]
        summary[f"{key}_mean"] = float(np.mean(values))
        summary[f"{key}_std"] = float(np.std(values))

    return summary


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------


def run_original_baseline(
    max_folds: Optional[int] = None,
    save_predictions: bool = False,
    run_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run the complete original descriptor baseline experiment.

    Parameters
    ----------
    max_folds:
        Optional cap on total folds processed. Useful for smoke testing.
    save_predictions:
        Whether to save per-fold predictions.
    run_name:
        Optional name suffix stored in run metadata.

    Returns
    -------
    Dict[str, Any]
        Summary results dictionary.
    """
    # -- Setup seeds and directories --
    set_seeds(RANDOM_SEED)
    ensure_directories()

    # -- Create run ID and directory --
    run_id = create_run_id(METHOD_NAME)
    if run_name:
        run_id = f"{run_id}_{run_name}"
    run_dir = init_run_dir(run_id)

    # -- Initialize run-specific logger --
    log_file = run_dir / "run.log"
    run_logger = setup_logger(
        name=f"pipeline.{METHOD_NAME}.{run_id}",
        log_file=log_file,
    )
    run_logger.info("Run ID: %s", run_id)
    run_logger.info("Run directory: %s", run_dir)

    # -- Build and save config --
    config = build_original_run_config(run_name=run_name)
    config["run_id"] = run_id
    save_json(config, run_dir / "config.json", overwrite=False)
    run_logger.info("Config saved. Settings: %s", config)

    # -- Load data --
    run_logger.info("Loading raw data...")
    descriptors, endpoints = load_raw_data()
    run_logger.info("Descriptors shape: %s", descriptors.shape)
    run_logger.info("Endpoints shape: %s", endpoints.shape)

    # -- Select endpoint --
    run_logger.info("Selecting endpoint: %s", TARGET_COLUMN)
    X_raw, y = select_default_endpoint_dataset(
        descriptors=descriptors,
        endpoints=endpoints,
    )
    run_logger.info("X_raw shape: %s", X_raw.shape)
    run_logger.info("y shape: %s", y.shape)

    # -- Cross-validation loop --
    n_total_folds = CV_N_SPLITS * CV_N_REPEATS
    effective_folds = min(max_folds, n_total_folds) if max_folds else n_total_folds
    run_logger.info(
        "Starting CV: %d splits x %d repeats = %d folds (running %d)",
        CV_N_SPLITS,
        CV_N_REPEATS,
        n_total_folds,
        effective_folds,
    )

    fold_results: List[Dict[str, Any]] = []
    folds_completed = 0

    for repeat_idx, fold_idx, train_indices, test_indices in iter_repeated_kfold_splits(
        X=X_raw,
        y=y,
    ):
        if max_folds is not None and folds_completed >= max_folds:
            run_logger.info(
                "Reached max_folds=%d limit. Stopping early.", max_folds
            )
            break

        fold_record = run_single_fold(
            X_raw=X_raw,
            y=y,
            train_indices=train_indices,
            test_indices=test_indices,
            repeat_idx=repeat_idx,
            fold_idx=fold_idx,
            run_id=run_id,
            save_predictions=save_predictions,
            run_dir=run_dir,
            run_logger=run_logger,
        )
        fold_results.append(fold_record)
        folds_completed += 1

        run_logger.info(
            "Completed fold %d/%d | RMSE=%.4f | MAE=%.4f | R2=%.4f | "
            "fit_time=%.2fs | total_time=%.2fs",
            folds_completed,
            effective_folds,
            fold_record.get("rmse", float("nan")),
            fold_record.get("mae", float("nan")),
            fold_record.get("r2", float("nan")),
            fold_record.get("fit_time", 0.0),
            fold_record.get("total_time", 0.0),
        )

    run_logger.info("All folds completed. Total: %d", folds_completed)

    # -- Save fold-level metrics --
    fold_df = metrics_to_dataframe(fold_results)
    save_csv(fold_df, run_dir / "fold_metrics.csv", overwrite=False)
    save_json(fold_results, run_dir / "fold_metrics.json", overwrite=False)
    run_logger.info("Fold metrics saved.")

    # -- Aggregate summary metrics --
    # Only aggregate over numeric metric and timing columns, not identifiers
    metric_timing_keys = ["rmse", "mae", "r2", "fit_time", "predict_time", "total_time"]
    metrics_only = [
        {k: r[k] for k in metric_timing_keys if k in r}
        for r in fold_results
    ]
    summary = summarize_metrics(metrics_only)

    run_logger.info("Summary metrics:")
    for k, v in summary.items():
        run_logger.info("  %s = %.4f", k, v)

    # -- Save summary metrics --
    save_json(summary, run_dir / "summary_metrics.json", overwrite=False)
    run_logger.info("Summary metrics saved to: %s", run_dir / "summary_metrics.json")

    # -- Build DR metadata for registry --
    if fold_results:
        n_features_final = fold_results[-1]["n_features"]
        dr_meta = build_dr_metadata(
            method_name=METHOD_NAME,
            n_components=n_features_final,
            original_dim=n_features_final,
            extra_metadata={
                "run_name": run_name or "",
                "folds_completed": folds_completed,
                "max_folds": max_folds,
            },
        )
    else:
        dr_meta = {"method": METHOD_NAME, "folds_completed": 0}

    # -- Register run in global registry --
    register_run(
        run_id=run_id,
        method_name=METHOD_NAME,
        metrics=summary,
        config=config,
        metadata=dr_meta,
    )
    run_logger.info("Run registered in global experiment registry.")
    run_logger.info("Run complete. All outputs saved to: %s", run_dir)

    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "folds_completed": folds_completed,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """
    Parse command-line arguments.

    Parameters
    ----------
    argv:
        Optional argument list (defaults to sys.argv).

    Returns
    -------
    argparse.Namespace
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Original descriptor baseline experiment. "
            "Evaluates XGBoost on preprocessed RDKit descriptors "
            "without dimensionality reduction."
        )
    )
    parser.add_argument(
        "--max-folds",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Run only the first N folds. "
            "Useful for smoke testing. Default: run all folds."
        ),
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        default=False,
        help="Save per-fold predictions to the run directory.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        metavar="SUFFIX",
        help="Optional string suffix appended to the run ID and stored in metadata.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    """
    Main CLI entry point for the original descriptor baseline experiment.
    """
    # Bootstrap a console logger before the run directory is created
    bootstrap_logger = setup_logger(name="pipeline.original_run")

    args = parse_args(argv)

    bootstrap_logger.info("Starting original descriptor baseline experiment.")
    bootstrap_logger.info(
        "Arguments: max_folds=%s, save_predictions=%s, run_name=%s",
        args.max_folds,
        args.save_predictions,
        args.run_name,
    )

    try:
        result = run_original_baseline(
            max_folds=args.max_folds,
            save_predictions=args.save_predictions,
            run_name=args.run_name,
        )
        bootstrap_logger.info(
            "Experiment complete. Run ID: %s | Folds: %d | Output: %s",
            result["run_id"],
            result["folds_completed"],
            result["run_dir"],
        )
    except Exception:
        bootstrap_logger.error(
            "Experiment failed with exception:\n%s", traceback.format_exc()
        )
        raise


if __name__ == "__main__":
    main()

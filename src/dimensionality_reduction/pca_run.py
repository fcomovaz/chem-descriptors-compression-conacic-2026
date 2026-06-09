"""
PCA dimensionality reduction experiment script.

This script evaluates XGBoost regression on PCA-reduced representations of preprocessed
RDKit molecular descriptors.

It serves as the template for other dimensionality reduction methods (UMAP, Autoencoder).
"""

from __future__ import annotations

import argparse
import logging
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.config.experiment_config import (
    CV_N_REPEATS,
    CV_N_SPLITS,
    METRICS,
    N_COMPONENTS_GRID,
    RANDOM_SEED,
    SAVE_PREDICTIONS,
    TARGET_COLUMN,
    SMILES_COLUMN,
)
from src.config.paths import ensure_directories
from src.data.load_data import load_raw_data
from src.data.preprocessing import preprocess_and_validate_train_test_split
from src.data.select_endpoint import select_default_endpoint_dataset
from src.data.split_data import get_train_test_from_indices, iter_repeated_kfold_splits
from src.dimensionality_reduction.base import (
    build_dr_metadata,
    build_representation_name,
    get_compression_percentage,
    get_compression_ratio,
    validate_embedding_shape,
    validate_n_components,
)
from src.modeling.evaluation import metrics_to_dataframe
from src.modeling.xgboost_train import train_predict_evaluate
from src.utils.io_utils import save_csv, save_json
from src.utils.logging_utils import setup_logger
from src.utils.reproducibility import set_seeds
from src.utils.run_registry import create_run_id, init_run_dir, register_run
from src.utils.timing import Timer

METHOD_NAME = "pca"

logger = logging.getLogger(__name__)


def build_pca_run_config(
    components: List[int], run_name: Optional[str] = None
) -> Dict[str, Any]:
    """
    Build the PCA run configuration dictionary.

    Parameters
    ----------
    components:
        List of component sizes evaluated in the experiment.
    run_name:
        Optional name suffix.

    Returns
    -------
    Dict[str, Any]
        Configuration dict.
    """
    config: Dict[str, Any] = {
        "method": METHOD_NAME,
        "target_column": TARGET_COLUMN,
        "smiles_column": SMILES_COLUMN,
        "cv_n_splits": CV_N_SPLITS,
        "cv_n_repeats": CV_N_REPEATS,
        "random_seed": RANDOM_SEED,
        "metrics": METRICS,
        "components_grid": components,
        "save_predictions": SAVE_PREDICTIONS,
    }
    if run_name:
        config["run_name"] = run_name
    return config


def run_single_fold(
    X_raw: pd.DataFrame,
    y: pd.Series,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    repeat_idx: int,
    fold_idx: int,
    run_id: str,
    components: List[int],
    save_predictions: bool = False,
    run_dir: Optional[Path] = None,
    run_logger: Optional[logging.Logger] = None,
) -> List[Dict[str, Any]]:
    """
    Execute one CV fold for all valid PCA components.

    Parameters
    ----------
    X_raw:
        Full raw feature matrix.
    y:
        Full target vector.
    train_indices:
        Train split indices.
    test_indices:
        Test split indices.
    repeat_idx:
        Repeat index.
    fold_idx:
        Fold index.
    run_id:
        Unique run ID.
    components:
        List of PCA components to evaluate.
    save_predictions:
        Whether to save predictions.
    run_dir:
        Directory for the run outputs.
    run_logger:
        Logger to log messages to.

    Returns
    -------
    List[Dict[str, Any]]
        List of fold result records (one per component).
    """
    active_logger = run_logger or logger

    active_logger.info("--- Repeat %d | Fold %d ---", repeat_idx, fold_idx)

    # 1. Split
    X_train_raw, X_test_raw, y_train, y_test = get_train_test_from_indices(
        X=X_raw,
        y=y,
        train_indices=train_indices,
        test_indices=test_indices,
    )
    active_logger.info(
        "Split sizes: train=%d, test=%d", len(y_train), len(y_test)
    )

    # 2. Preprocess (fit on train only, transform train/test)
    X_train_processed, X_test_processed, prep_artifacts = (
        preprocess_and_validate_train_test_split(
            X_train_raw=X_train_raw,
            X_test_raw=X_test_raw,
        )
    )

    n_features = X_train_processed.shape[1]
    active_logger.info("Processed train shape: %s", X_train_processed.shape)
    active_logger.info("Processed test shape: %s", X_test_processed.shape)
    active_logger.info("Selected descriptor features: %d", n_features)
    active_logger.info(
        "Removed zero-variance features: %d",
        len(prep_artifacts.removed_zero_variance_columns),
    )

    if prep_artifacts.removed_zero_variance_columns:
        active_logger.info(
            "Removed zero-variance columns: %s",
            prep_artifacts.removed_zero_variance_columns,
        )

    fold_records: List[Dict[str, Any]] = []

    for n_comp in components:
        # Validate component
        try:
            validate_n_components(n_comp, n_features)
        except ValueError as e:
            active_logger.warning(
                "Skipping components=%d for Repeat %d | Fold %d: %s",
                n_comp,
                repeat_idx,
                fold_idx,
                str(e),
            )
            continue

        active_logger.info("Applying PCA with n_components=%d", n_comp)

        # Fit and transform PCA on train only, transform test
        pca = PCA(n_components=n_comp, random_state=RANDOM_SEED)

        with Timer(f"PCA fit and transform train (n={n_comp})") as timer_fit:
            X_train_pca = pca.fit_transform(X_train_processed)
        pca_fit_time = timer_fit.elapsed_time or 0.0

        with Timer(f"PCA transform test (n={n_comp})") as timer_trans:
            X_test_pca = pca.transform(X_test_processed)
        pca_transform_time = timer_trans.elapsed_time or 0.0

        validate_embedding_shape(X_train_pca, len(y_train), n_comp)
        validate_embedding_shape(X_test_pca, len(y_test), n_comp)

        explained_var = float(np.sum(pca.explained_variance_ratio_))
        active_logger.info("PCA cumulative explained variance: %.4f", explained_var)
        active_logger.info("PCA fit time: %.4fs", pca_fit_time)
        active_logger.info("PCA transform time: %.4fs", pca_transform_time)

        # Train and evaluate XGBoost
        model, predictions, metrics, timings = train_predict_evaluate(
            X_train=X_train_pca,
            y_train=y_train.to_numpy(dtype=np.float64),
            X_test=X_test_pca,
            y_test=y_test.to_numpy(dtype=np.float64),
        )

        active_logger.info(
            "Fold metrics (n_components=%d): %s",
            n_comp,
            {k: f"{v:.4f}" for k, v in metrics.items()},
        )

        # Compression calculations
        compression_ratio = get_compression_ratio(n_comp, n_features)
        compression_pct = get_compression_percentage(n_comp, n_features)
        rep_name = build_representation_name(METHOD_NAME, n_comp)

        fold_record: Dict[str, Any] = {
            "run_id": run_id,
            "method": METHOD_NAME,
            "representation": rep_name,
            "repeat": int(repeat_idx),
            "fold": int(fold_idx),
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
            "n_features": int(n_features),
            "n_components": int(n_comp),
            "removed_zero_variance_count": int(
                len(prep_artifacts.removed_zero_variance_columns)
            ),
            "removed_zero_variance_columns": ",".join(
                prep_artifacts.removed_zero_variance_columns
            ),
            "compression_ratio": float(compression_ratio),
            "compression_percentage": float(compression_pct),
            "pca_explained_variance_ratio_sum": float(explained_var),
            "pca_fit_time": float(pca_fit_time),
            "pca_transform_time": float(pca_transform_time),
        }

        # Add model evaluation metrics
        for k, v in metrics.items():
            fold_record[k] = float(v)

        # Add model timings
        fold_record["fit_time"] = float(timings.get("fit_time", 0.0))
        fold_record["predict_time"] = float(timings.get("predict_time", 0.0))
        fold_record["total_time"] = float(timings.get("total_time", 0.0))

        fold_records.append(fold_record)

        # Optional prediction save
        if save_predictions and run_dir is not None:
            pred_df = pd.DataFrame(
                {
                    "y_true": y_test.to_numpy(dtype=np.float64),
                    "y_pred": predictions,
                    "repeat": repeat_idx,
                    "fold": fold_idx,
                }
            )
            pred_path = (
                run_dir
                / f"predictions_repeat{repeat_idx}_fold{fold_idx}_pca{n_comp}.csv"
            )
            save_csv(pred_df, pred_path, overwrite=False)
            active_logger.info("Predictions saved to: %s", pred_path)

    return fold_records


def aggregate_pca_results(
    fold_results: List[Dict[str, Any]]
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Aggregate per-fold results across PCA component sizes.

    Parameters
    ----------
    fold_results:
        List of all individual fold-component dictionaries.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        - DataFrame of summarized metrics aggregated by n_components.
        - JSON summary dict mapping component keys to metrics.
    """
    df = pd.DataFrame(fold_results)

    metric_timing_keys = [
        "rmse",
        "mae",
        "r2",
        "pca_explained_variance_ratio_sum",
        "pca_fit_time",
        "pca_transform_time",
        "fit_time",
        "predict_time",
        "total_time",
    ]

    summary_records = []
    summary_dict = {}

    grouped = df.groupby("n_components")
    for n_comp, group in grouped:
        comp_summary: Dict[str, Any] = {"n_components": int(n_comp)}

        for key in metric_timing_keys:
            if key in group.columns:
                values = group[key].dropna().to_numpy(dtype=np.float64)
                comp_summary[f"{key}_mean"] = float(np.mean(values))
                comp_summary[f"{key}_std"] = float(np.std(values))

        summary_records.append(comp_summary)
        summary_dict[str(n_comp)] = comp_summary

    summary_df = pd.DataFrame(summary_records)
    return summary_df, summary_dict


def run_pca_experiment(
    max_folds: Optional[int] = None,
    components: Optional[List[int]] = None,
    save_predictions: bool = False,
    run_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run the complete PCA experiment pipeline.

    Parameters
    ----------
    max_folds:
        Optional fold cap.
    components:
        Optional components list override.
    save_predictions:
        Whether to save predictions.
    run_name:
        Optional run name suffix.

    Returns
    -------
    Dict[str, Any]
        Run summary outcomes dictionary.
    """
    set_seeds(RANDOM_SEED)
    ensure_directories()

    # Determine components grid
    eval_components = components if components is not None else N_COMPONENTS_GRID

    run_id = create_run_id(METHOD_NAME)
    if run_name:
        run_id = f"{run_id}_{run_name}"
    run_dir = init_run_dir(run_id)

    log_file = run_dir / "run.log"
    run_logger = setup_logger(
        name=f"pipeline.{METHOD_NAME}.{run_id}",
        log_file=log_file,
    )
    run_logger.info("Run ID: %s", run_id)
    run_logger.info("Run directory: %s", run_dir)

    config = build_pca_run_config(components=eval_components, run_name=run_name)
    config["run_id"] = run_id
    save_json(config, run_dir / "config.json", overwrite=False)
    run_logger.info("Config saved: %s", config)

    run_logger.info("Loading raw data...")
    descriptors, endpoints = load_raw_data()
    run_logger.info("Descriptors shape: %s", descriptors.shape)
    run_logger.info("Endpoints shape: %s", endpoints.shape)

    run_logger.info("Selecting endpoint: %s", TARGET_COLUMN)
    X_raw, y = select_default_endpoint_dataset(
        descriptors=descriptors,
        endpoints=endpoints,
    )
    run_logger.info("X_raw shape: %s", X_raw.shape)
    run_logger.info("y shape: %s", y.shape)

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

        fold_records = run_single_fold(
            X_raw=X_raw,
            y=y,
            train_indices=train_indices,
            test_indices=test_indices,
            repeat_idx=repeat_idx,
            fold_idx=fold_idx,
            run_id=run_id,
            components=eval_components,
            save_predictions=save_predictions,
            run_dir=run_dir,
            run_logger=run_logger,
        )
        fold_results.extend(fold_records)
        folds_completed += 1

        run_logger.info(
            "Completed fold %d/%d for components grid.",
            folds_completed,
            effective_folds,
        )

    run_logger.info("All folds completed. Total: %d", folds_completed)

    # Save fold-level metrics
    fold_df = metrics_to_dataframe(fold_results)
    save_csv(fold_df, run_dir / "fold_metrics.csv", overwrite=False)
    save_json(fold_results, run_dir / "fold_metrics.json", overwrite=False)
    run_logger.info("Fold-level metrics saved.")

    # Aggregate summaries
    summary_df, summary_dict = aggregate_pca_results(fold_results)
    save_csv(summary_df, run_dir / "summary_metrics.csv", overwrite=False)
    save_json(summary_dict, run_dir / "summary_metrics.json", overwrite=False)
    run_logger.info("Summary metrics saved.")

    # Find the best configuration by lowest rmse_mean
    best_rmse = float("inf")
    best_comp = None
    best_record = None

    for comp_str, record in summary_dict.items():
        rmse_mean = record.get("rmse_mean", float("inf"))
        if rmse_mean < best_rmse:
            best_rmse = rmse_mean
            best_comp = int(comp_str)
            best_record = record

    if best_record is not None and fold_results:
        # Reference last fold details for original dimension size
        original_dim = fold_results[-1]["n_features"]
        run_logger.info(
            "Best PCA configuration: n_components=%d with RMSE_mean=%.4f",
            best_comp,
            best_rmse,
        )

        dr_meta = build_dr_metadata(
            method_name=METHOD_NAME,
            n_components=best_comp,
            original_dim=original_dim,
            extra_metadata={
                "run_name": run_name or "",
                "folds_completed": folds_completed,
                "max_folds": max_folds,
                "best_rmse_mean": best_rmse,
                "best_mae_mean": best_record.get("mae_mean", 0.0),
                "best_r2_mean": best_record.get("r2_mean", 0.0),
            },
        )

        # Prep registry-formatted metrics
        registry_metrics = {
            "rmse": best_rmse,
            "mae": best_record.get("mae_mean", 0.0),
            "r2": best_record.get("r2_mean", 0.0),
            # Also include the mean timing and details requested for the registry
            "best_n_components": best_comp,
            "best_rmse_mean": best_rmse,
            "best_mae_mean": best_record.get("mae_mean", 0.0),
            "best_r2_mean": best_record.get("r2_mean", 0.0),
        }
    else:
        dr_meta = {"method": METHOD_NAME, "folds_completed": 0}
        registry_metrics = {}

    # Register the run using the best config metrics
    register_run(
        run_id=run_id,
        method_name=METHOD_NAME,
        metrics=registry_metrics,
        config=config,
        metadata=dr_meta,
    )
    run_logger.info("Run registered in global experiment registry.")
    run_logger.info("Run complete. All outputs saved to: %s", run_dir)

    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "folds_completed": folds_completed,
        "summary": summary_dict,
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """
    Parse CLI arguments.
    """
    parser = argparse.ArgumentParser(
        description="PCA Dimensionality Reduction Experiment."
    )
    parser.add_argument(
        "--max-folds",
        type=int,
        default=None,
        metavar="N",
        help="Run only the first N folds. Default: run all.",
    )
    parser.add_argument(
        "--components",
        type=str,
        default=None,
        metavar="GRID",
        help="Comma-separated component grid, e.g. 2,4,8",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        default=False,
        help="Save per-fold predictions to run directory.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        metavar="SUFFIX",
        help="Optional string suffix appended to run ID.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    """
    Main CLI entry point.
    """
    bootstrap_logger = setup_logger(name="pipeline.pca_run")
    args = parse_args(argv)

    components_list = None
    if args.components:
        try:
            components_list = [int(c.strip()) for c in args.components.split(",")]
        except ValueError:
            bootstrap_logger.error(
                "Invalid value for --components: %s. Must be comma-separated integers.",
                args.components,
            )
            raise

    bootstrap_logger.info("Starting PCA experiment run.")
    try:
        result = run_pca_experiment(
            max_folds=args.max_folds,
            components=components_list,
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

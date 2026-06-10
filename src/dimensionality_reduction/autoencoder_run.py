"""
Autoencoder dimensionality reduction experiment script.
This script evaluates XGBoost regression on Autoencoder-reduced representations of preprocessed
RDKit molecular descriptors.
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
# Suppress TensorFlow logging warnings before importing it
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow.keras import Model, Input
from tensorflow.keras.layers import Dense, Dropout, GaussianNoise
from tensorflow.keras.regularizers import l1, l2
from tensorflow.keras.callbacks import EarlyStopping
from src.config.experiment_config import (
    CV_N_REPEATS,
    CV_N_SPLITS,
    METRICS,
    N_COMPONENTS_GRID,
    RANDOM_SEED,
    SAVE_PREDICTIONS,
    TARGET_COLUMN,
    SMILES_COLUMN,
    AUTOENCODER_CONFIG as DEFAULT_AE_CONFIG,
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
METHOD_NAME = "autoencoder"
logger = logging.getLogger(__name__)
# Valid and default AE types
SUPPORTED_AE_TYPES = ["mlp", "denoising", "sparse", "regularized", "residual"]
DEFAULT_AE_TYPES = ["mlp", "denoising", "sparse"]
AE_TYPE_ALIASES = {
    "contractive_like": "regularized",
}
def build_autoencoder_model(
    input_dim: int,
    latent_dim: int,
    ae_type: str,
    learning_rate: float = 1e-3,
    l1_reg: float = 1e-5,
    l2_reg: float = 1e-5,
    dropout_rate: float = 0.2,
) -> Tuple[Model, Model]:
    """
    Build the autoencoder model and the encoder model dynamically.
    Parameters
    ----------
    input_dim:
        Dimension of the input features.
    latent_dim:
        Dimension of the latent representation (bottleneck).
    ae_type:
        Type of autoencoder ("mlp", "denoising", "sparse", "regularized", "residual").
    learning_rate:
        Optimizer learning rate.
    l1_reg:
        L1 regularization factor for sparse autoencoder latent activity.
    l2_reg:
        L2 regularization factor for regularized autoencoder kernels.
    dropout_rate:
        Dropout rate for regularized autoencoder.
    Returns
    -------
    Tuple[Model, Model]
        - Compiled autoencoder model.
        - Encoder model.
    """
    # Input layer
    inputs = Input(shape=(input_dim,), name="ae_input")
    # Denoising type adds noise on input
    if ae_type == "denoising":
        x = GaussianNoise(0.1, name="input_noise")(inputs)
    else:
        x = inputs
    # Monotonic encoder hidden dims logic
    encoder_hidden_dims = [d for d in [128, 64, 32, 16] if d > latent_dim]
    # Encoder hidden layers
    for i, dim in enumerate(encoder_hidden_dims):
        if ae_type == "regularized":
            x = Dense(
                dim,
                activation="relu",
                kernel_regularizer=l2(l2_reg),
                name=f"enc_dense_{i}",
            )(x)
            x = Dropout(dropout_rate, name=f"enc_dropout_{i}")(x)
        elif ae_type == "residual":
            h = Dense(dim, activation="relu", name=f"enc_dense_{i}")(x)
            d_in = x.shape[-1]
            if d_in == dim:
                x = x + h
            else:
                proj = Dense(dim, activation="linear", name=f"enc_proj_{i}")(x)
                x = proj + h
        else:
            x = Dense(dim, activation="relu", name=f"enc_dense_{i}")(x)
    # Latent (bottleneck) layer
    if ae_type == "sparse":
        latent = Dense(
            latent_dim,
            activation="linear",
            activity_regularizer=l1(l1_reg),
            name="latent_layer",
        )(x)
    else:
        latent = Dense(latent_dim, activation="linear", name="latent_layer")(x)
    encoder = Model(inputs, latent, name="encoder")
    # Decoder hidden layers
    decoder_hidden_dims = list(reversed(encoder_hidden_dims))
    x = latent
    for i, dim in enumerate(decoder_hidden_dims):
        if ae_type == "regularized":
            x = Dense(
                dim,
                activation="relu",
                kernel_regularizer=l2(l2_reg),
                name=f"dec_dense_{i}",
            )(x)
            x = Dropout(dropout_rate, name=f"dec_dropout_{i}")(x)
        elif ae_type == "residual":
            h = Dense(dim, activation="relu", name=f"dec_dense_{i}")(x)
            d_in = x.shape[-1]
            if d_in == dim:
                x = x + h
            else:
                proj = Dense(dim, activation="linear", name=f"dec_proj_{i}")(x)
                x = proj + h
        else:
            x = Dense(dim, activation="relu", name=f"dec_dense_{i}")(x)
    # Output layer
    outputs = Dense(input_dim, activation="linear", name="ae_output")(x)
    autoencoder = Model(inputs, outputs, name="autoencoder")
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    autoencoder.compile(optimizer=optimizer, loss="mse")
    return autoencoder, encoder
def build_ae_run_config(
    components: List[int],
    ae_types: List[str],
    run_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build the autoencoder run configuration dictionary.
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
        "ae_types": ae_types,
        "save_predictions": SAVE_PREDICTIONS,
        "epochs": DEFAULT_AE_CONFIG.get("epochs", 50),
        "batch_size": DEFAULT_AE_CONFIG.get("batch_size", 256),
        "early_stopping_patience": DEFAULT_AE_CONFIG.get("early_stopping_patience", 5),
        "learning_rate": DEFAULT_AE_CONFIG.get("learning_rate", 1e-3),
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
    ae_types: List[str],
    save_predictions: bool = False,
    run_dir: Optional[Path] = None,
    run_logger: Optional[logging.Logger] = None,
) -> List[Dict[str, Any]]:
    """
    Execute one CV fold for all valid latent dimensions and selected AE types.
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
    # 2. Preprocess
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
    epochs = DEFAULT_AE_CONFIG.get("epochs", 50)
    batch_size = DEFAULT_AE_CONFIG.get("batch_size", 256)
    patience = DEFAULT_AE_CONFIG.get("early_stopping_patience", 5)
    lr = DEFAULT_AE_CONFIG.get("learning_rate", 1e-3)
    for latent_dim in components:
        # Validate component
        try:
            validate_n_components(latent_dim, n_features)
        except ValueError as e:
            active_logger.warning(
                "Skipping latent_dim=%d for Repeat %d | Fold %d: %s",
                latent_dim,
                repeat_idx,
                fold_idx,
                str(e),
            )
            continue
        encoder_hidden_dims = [d for d in [128, 64, 32, 16] if d > latent_dim]
        for ae_type in ae_types:
            active_logger.info(
                "Training %s Autoencoder with latent_dim=%d", ae_type, latent_dim
            )
            active_logger.info("Encoder hidden dims: %s", encoder_hidden_dims)
            # Re-seed for reproducibility prior to constructing and fitting model
            tf.keras.utils.set_random_seed(RANDOM_SEED)
            autoencoder, encoder = build_autoencoder_model(
                input_dim=n_features,
                latent_dim=latent_dim,
                ae_type=ae_type,
                learning_rate=lr,
            )
            early_stop = EarlyStopping(
                monitor="val_loss",
                patience=patience,
                restore_best_weights=True,
                verbose=0,
            )
            # Fit autoencoder only on train
            with Timer(f"Autoencoder train ({ae_type}, n={latent_dim})") as timer_fit:
                history = autoencoder.fit(
                    X_train_processed,
                    X_train_processed,
                    epochs=epochs,
                    batch_size=batch_size,
                    validation_split=0.2,
                    callbacks=[early_stop],
                    verbose=0,
                )
            ae_train_time = timer_fit.elapsed_time or 0.0
            # Encode train and test only using the trained encoder
            with Timer(f"Autoencoder transform ({ae_type}, n={latent_dim})") as timer_trans:
                X_train_latent = encoder.predict(X_train_processed, verbose=0)
                X_test_latent = encoder.predict(X_test_processed, verbose=0)
            ae_transform_time = timer_trans.elapsed_time or 0.0
            validate_embedding_shape(X_train_latent, len(y_train), latent_dim)
            validate_embedding_shape(X_test_latent, len(y_test), latent_dim)
            # Get final and validation loss
            recon_loss = float(history.history["loss"][-1])
            val_loss = float(history.history["val_loss"][-1])
            best_val_loss = float(np.min(history.history["val_loss"]))
            epochs_trained = len(history.history["loss"])
            best_epoch = int(np.argmin(history.history["val_loss"])) + 1
            parameter_count = int(autoencoder.count_params())
            active_logger.info(
                "AE Train Time: %.4fs, Transform Time: %.4fs, Best Val Loss: %.4f",
                ae_train_time,
                ae_transform_time,
                best_val_loss,
            )
            # Train and evaluate XGBoost
            model, predictions, metrics, timings = train_predict_evaluate(
                X_train=X_train_latent,
                y_train=y_train.to_numpy(dtype=np.float64),
                X_test=X_test_latent,
                y_test=y_test.to_numpy(dtype=np.float64),
            )
            active_logger.info(
                "Fold metrics (ae_type=%s, latent_dim=%d): %s",
                ae_type,
                latent_dim,
                {k: f"{v:.4f}" for k, v in metrics.items()},
            )
            compression_ratio = get_compression_ratio(latent_dim, n_features)
            compression_pct = get_compression_percentage(latent_dim, n_features)
            rep_name = build_representation_name(f"{METHOD_NAME}_{ae_type}", latent_dim)
            fold_record: Dict[str, Any] = {
                "run_id": run_id,
                "method": METHOD_NAME,
                "ae_type": ae_type,
                "representation": rep_name,
                "repeat": int(repeat_idx),
                "fold": int(fold_idx),
                "n_train": int(len(y_train)),
                "n_test": int(len(y_test)),
                "n_features": int(n_features),
                "n_components": int(latent_dim),
                "latent_dim": int(latent_dim),
                "embedding_dimension": int(latent_dim),
                "removed_zero_variance_count": int(
                    len(prep_artifacts.removed_zero_variance_columns)
                ),
                "removed_zero_variance_columns": ",".join(
                    prep_artifacts.removed_zero_variance_columns
                ),
                "compression_ratio": float(compression_ratio),
                "compression_percentage": float(compression_pct),
                "encoder_hidden_dims": "-".join(map(str, encoder_hidden_dims)) if encoder_hidden_dims else "none",
                "ae_train_time": float(ae_train_time),
                "ae_transform_time": float(ae_transform_time),
                "reconstruction_loss": float(recon_loss),
                "validation_loss": float(best_val_loss),  # using best validation loss as requested
                "ae_parameter_count": int(parameter_count),
                "ae_epochs_trained": int(epochs_trained),
                "ae_best_epoch": int(best_epoch),
            }
            for k, v in metrics.items():
                fold_record[k] = float(v)
            fold_record["fit_time"] = float(timings.get("fit_time", 0.0))
            fold_record["predict_time"] = float(timings.get("predict_time", 0.0))
            fold_record["total_time"] = float(timings.get("total_time", 0.0))
            fold_records.append(fold_record)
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
                    / f"predictions_repeat{repeat_idx}_fold{fold_idx}_{ae_type}_ae{latent_dim}.csv"
                )
                save_csv(pred_df, pred_path, overwrite=False)
                active_logger.info("Predictions saved to: %s", pred_path)
    return fold_records
def aggregate_ae_results(
    fold_results: List[Dict[str, Any]]
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Aggregate fold results by ae_type and n_components.
    """
    df = pd.DataFrame(fold_results)
    metric_timing_keys = [
        "rmse",
        "mae",
        "r2",
        "ae_train_time",
        "ae_transform_time",
        "reconstruction_loss",
        "validation_loss",
        "fit_time",
        "predict_time",
        "total_time",
    ]
    summary_records = []
    summary_dict = {}
    grouped = df.groupby(["ae_type", "n_components"])
    for (ae_type, n_comp), group in grouped:
        group_key = f"{ae_type}_ae{n_comp}"
        comp_summary: Dict[str, Any] = {
            "ae_type": str(ae_type),
            "n_components": int(n_comp),
        }
        for key in metric_timing_keys:
            if key in group.columns:
                values = group[key].dropna().to_numpy(dtype=np.float64)
                comp_summary[f"{key}_mean"] = float(np.mean(values))
                comp_summary[f"{key}_std"] = float(np.std(values))
        summary_records.append(comp_summary)
        summary_dict[group_key] = comp_summary
    summary_df = pd.DataFrame(summary_records)
    return summary_df, summary_dict
def run_autoencoder_experiment(
    max_folds: Optional[int] = None,
    components: Optional[List[int]] = None,
    ae_types: Optional[List[str]] = None,
    save_predictions: bool = False,
    run_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run the complete Autoencoder experiment pipeline.
    """
    set_seeds(RANDOM_SEED)
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    ensure_directories()
    eval_components = components if components is not None else N_COMPONENTS_GRID
    # Resolve ae_types and aliases
    raw_ae_types = ae_types if ae_types is not None else DEFAULT_AE_TYPES
    resolved_ae_types = []
    for t in raw_ae_types:
        t_clean = t.strip().lower()
        resolved = AE_TYPE_ALIASES.get(t_clean, t_clean)
        if resolved not in SUPPORTED_AE_TYPES:
            raise ValueError(
                f"Unsupported autoencoder type: {t}. Supported types: {SUPPORTED_AE_TYPES}"
            )
        resolved_ae_types.append(resolved)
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
    config = build_ae_run_config(
        components=eval_components,
        ae_types=resolved_ae_types,
        run_name=run_name,
    )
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
            ae_types=resolved_ae_types,
            save_predictions=save_predictions,
            run_dir=run_dir,
            run_logger=run_logger,
        )
        fold_results.extend(fold_records)
        folds_completed += 1
        run_logger.info(
            "Completed fold %d/%d for Autoencoder grid.",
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
    summary_df, summary_dict = aggregate_ae_results(fold_results)
    save_csv(summary_df, run_dir / "summary_metrics.csv", overwrite=False)
    save_json(summary_dict, run_dir / "summary_metrics.json", overwrite=False)
    run_logger.info("Summary metrics saved.")
    # Find the best configuration by lowest rmse_mean
    best_rmse = float("inf")
    best_comp = None
    best_ae_type = None
    best_record = None
    for key_str, record in summary_dict.items():
        rmse_mean = record.get("rmse_mean", float("inf"))
        if rmse_mean < best_rmse:
            best_rmse = rmse_mean
            best_comp = int(record["n_components"])
            best_ae_type = str(record["ae_type"])
            best_record = record
    if best_record is not None and fold_results:
        original_dim = fold_results[-1]["n_features"]
        run_logger.info(
            "Best Autoencoder configuration: %s with n_components=%d and RMSE_mean=%.4f",
            best_ae_type,
            best_comp,
            best_rmse,
        )
        dr_meta = build_dr_metadata(
            method_name=f"{METHOD_NAME}_{best_ae_type}",
            n_components=best_comp,
            original_dim=original_dim,
            extra_metadata={
                "run_name": run_name or "",
                "folds_completed": folds_completed,
                "max_folds": max_folds,
                "best_rmse_mean": best_rmse,
                "best_mae_mean": best_record.get("mae_mean", 0.0),
                "best_r2_mean": best_record.get("r2_mean", 0.0),
                "best_ae_type": best_ae_type,
            },
        )
        registry_metrics = {
            "rmse": best_rmse,
            "mae": best_record.get("mae_mean", 0.0),
            "r2": best_record.get("r2_mean", 0.0),
            "best_ae_type": best_ae_type,
            "best_n_components": best_comp,
            "best_rmse_mean": best_rmse,
            "best_mae_mean": best_record.get("mae_mean", 0.0),
            "best_r2_mean": best_record.get("r2_mean", 0.0),
        }
    else:
        dr_meta = {"method": METHOD_NAME, "folds_completed": 0}
        registry_metrics = {}
    # Register run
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
        description="Autoencoder Dimensionality Reduction Experiment."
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
        "--ae-types",
        type=str,
        default=None,
        metavar="TYPES",
        help="Comma-separated autoencoder types, e.g. mlp,denoising,sparse,regularized,residual",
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
    bootstrap_logger = setup_logger(name="pipeline.autoencoder_run")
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
    ae_types_list = None
    if args.ae_types:
        ae_types_list = [t.strip() for t in args.ae_types.split(",")]
    bootstrap_logger.info("Starting Autoencoder experiment run.")
    try:
        result = run_autoencoder_experiment(
            max_folds=args.max_folds,
            components=components_list,
            ae_types=ae_types_list,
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

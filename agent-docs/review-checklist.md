# Review Checklist

## General

- Code uses English.
- No hardcoded absolute paths.
- Imports are clean.
- Functions are modular.
- Scripts can run independently.

## Leakage Safety

- Splitting happens before preprocessing.
- Zero-variance filtering is fitted on train only.
- Scaling is fitted on train only.
- Dimensionality reduction is fitted on train only.
- Test data is only transformed, never fitted.

## Outputs

- Outputs go under outputs/runs/<run_id>/.
- No overwriting of previous runs.
- Config is saved.
- Metrics are saved.
- Logs are saved.
- Timing is saved.

## Reproducibility

- Random seed is used.
- Random seed is logged.
- CV settings are logged.
- Method parameters are logged.

## Agent Safety

- Only allowed files are modified.
- Existing contracts are respected.
- Ambiguities are documented in known-issues.md.

## original_run.py Specific

- A unique `run_id` is created via `create_run_id("original")`.
- Logging is initialized with a run-specific log file under `run_dir/run.log`.
- Seeds are set via `set_seeds(RANDOM_SEED)` before any data processing.
- Data is loaded using `load_raw_data()`.
- Endpoint is selected using `select_default_endpoint_dataset()` with config values.
- RepeatedKFold splits are generated using `iter_repeated_kfold_splits()` with config values.
- `get_train_test_from_indices()` is used for each fold split.
- `preprocess_and_validate_train_test_split()` is called inside the fold loop (no global fit).
- No dimensionality reduction is applied: `X_train_repr = X_train_processed.to_numpy()`.
- `train_predict_evaluate()` is called and its tuple `(model, predictions, metrics, timings)` is unpacked.
- Per-fold results include: run_id, method, representation, repeat, fold, n_train, n_test,
  n_features, n_components, compression_ratio, compression_percentage, rmse, mae, r2,
  fit_time, predict_time, total_time.
- `fold_metrics.csv` and `fold_metrics.json` are saved.
- `summary_metrics.json` is saved with mean/std over metric and timing columns.
- `register_run()` is called once after aggregation.
- `--max-folds` CLI flag is implemented and exits the loop cleanly.
- `--save-predictions` is implemented with per-fold CSV files.
- `--run-name` suffix is appended to run_id if provided.
- `if __name__ == "__main__": main()` guard is present.
- No experiment values (endpoint, seed, CV params, XGBoost params) are hardcoded in the script.

## PCA Run Checklist

- Uses `original_run.py` as logging/output reference.
- Fits preprocessing on train only.
- Fits PCA on train only.
- Transforms test using train-fitted PCA.
- Evaluates components from config or CLI.
- Logs processed feature count and removed zero-variance columns.
- Logs PCA explained variance.
- Saves fold metrics and grouped summary metrics.
- Registers best PCA configuration in registry.
- Is import-safe.

## UMAP Run Checklist

- Uses `pca_run.py` as logging/output/aggregation template.
- Fits preprocessing on train only.
- Fits UMAP on train only.
- Transforms test using train-fitted UMAP.
- Evaluates components from config or CLI.
- Logs processed feature count, zero-variance columns, and UMAP parameters (`n_neighbors`, `min_dist`, `metric`).
- Logs and reports embedding shapes, fit, and transform timings.
- Omit PCA-style explained variance from metrics and logging.
- Saves fold metrics and grouped summary metrics.
- Registers best UMAP configuration in registry.
- Is import-safe.


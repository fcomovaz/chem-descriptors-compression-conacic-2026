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
- Logging is initialized with a run-specific log file.
- Seeds are set before any data processing.
- Data is loaded from raw files using `load_data`.
- Endpoint is selected using `select_endpoint` with config values.
- RepeatedKFold splits are generated using `split_data` with config values.
- Preprocessing is fitted on train split only, then applied to both splits.
- No dimensionality reduction is applied; preprocessed descriptors are used directly.
- `train_predict_evaluate` is called and its tuple return `(model, predictions, metrics, timings)` is unpacked correctly.
- Per-fold metrics and timings are collected into lists.
- Metrics are aggregated using `summarize_metrics`.
- `config.json` and `metrics.json` are saved under `outputs/runs/<run_id>/`.
- `register_run` is called to update the global experiment registry CSV.
- Exceptions are caught and logged with full tracebacks.
- No experiment values (endpoint, seed, CV params, XGBoost params) are hardcoded.

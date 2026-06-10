# Known Issues

## Runtime Risk

UMAP and Autoencoder experiments may be expensive with more than 45k molecules. These risks
remain method-specific and do not affect the original baseline or PCA pipelines.

## Statistical Testing

Friedman/Nemenyi is deferred for the conference version and should not block the main pipeline.

## Modeling Issues

- No known modeling issues have been identified at this stage.
- **Dependency check**: The presence of the `xgboost` library must be verified in the execution
  environment since modeling functions require it for pipeline runs.
- **Parameter configuration**: Endpoint name, SMILES column, and training parameters are read
  from `src/config/experiment_config.py` and must never be hardcoded.
- **Return type**: `train_predict_evaluate` returns a tuple `(model, predictions, metrics, timings)`,
  not a dictionary. Callers must unpack accordingly.

## Dimensionality Reduction Base Issues

- No known issues exist for the DR base utility layer at this stage.
- Method-specific runs (PCA, UMAP, Autoencoder) are implemented as individual scripts.

## Original Baseline Issues

- No known issues with the original baseline script.
- **Runtime note**: A full 4x2 RepeatedKFold run with XGBoost on the full descriptor set may be
  slow depending on dataset size and hardware. Use `--max-folds 1` for quick validation.
- **predictions.csv overlap**: If `--save-predictions` is used across multiple runs, each run
  writes its own run directory; no cross-run collision is possible.

## UMAP Issues

- **Runtime Cost**: UMAP is computationally expensive on large datasets compared to PCA. Using `--max-folds` is highly recommended for quick testing.
- **Reproducibility**: UMAP's reproducibility depends heavily on `random_state`.
- **Explained Variance**: UMAP does not provide PCA-style explained variance. Metric keys and logs should omit cumulative explained variance and report neighborhood details instead.

## Autoencoder Issues

- **TensorFlow Dependency**: Requires `tensorflow` to be installed in the execution environment.
- **GPU Acceleration**: Will run faster on systems with GPU acceleration, but is built to fall back and run cleanly on CPU.
- **Runtime Cost**: Training neural autoencoders per-fold across a grid of bottleneck dimensions is computationally intensive. Using `--max-folds` and smaller components/types grids is recommended for smoke testing.

## Environment and Git


- **TensorFlow noise**: TensorFlow may emit verbose warnings during import. Seed utilities
  attempt to mute them, but TF is optional and not required for non-Autoencoder methods.
- **outputs/ directory**: Must remain ignored by Git. Do not commit generated artifacts.
- **__pycache__/ directories**: Must not be committed. Verify `.gitignore` covers them.
- **Target and SMILES columns**: Verify that `TARGET_COLUMN` and `SMILES_COLUMN` in
  `experiment_config.py` match the actual CSV column headers in the dataset.

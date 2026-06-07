# Known Issues

## Runtime Risk

UMAP and Autoencoder experiments may be expensive with more than 45k molecules. These risks remain method-specific and do not affect the original baseline or PCA pipelines.

## Statistical Testing

Friedman/Nemenyi is deferred for the conference version and should not block the main pipeline.

## Modeling Issues

- No known modeling issues have been identified at this stage.
- **Dependency check**: The presence of the `xgboost` library must be verified in the execution environment since modeling functions require it for pipeline runs.
- **Parameter configuration**: The current endpoint name, SMILES column name, and training parameters must not be hardcoded, as they are dynamically read from and controlled by `src/config/experiment_config.py`.
- **Return type**: `train_predict_evaluate` currently returns a tuple `(model, predictions, metrics, timings)`, not a dictionary. Callers must unpack accordingly.

## Dimensionality Reduction Base Issues

- No known issues exist for the DR base utility layer at this stage.
- Method-specific runs (PCA, UMAP, Autoencoder) are implemented as individual run scripts, each handling their respective dependencies and configurations.

## Environment and Git

- **TensorFlow noise**: TensorFlow may emit verbose warnings during import. The reproducibility utilities attempt to set deterministic flags and reduce noise, but TF is optional and not required for non-Autoencoder methods.
- **outputs/ directory**: Must remain ignored by Git. Do not commit generated artifacts.
- **__pycache__/ directories**: Must not be committed. Verify `.gitignore` covers them.
- **Target and SMILES columns**: Verify that `TARGET_COLUMN` and `SMILES_COLUMN` in `experiment_config.py` match the actual CSV column headers in the dataset.

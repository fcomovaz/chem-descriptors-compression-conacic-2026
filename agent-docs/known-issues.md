# Known Issues

## Runtime Risk

UMAP and Autoencoder experiments may be expensive with more than 45k molecules. These risks remain method-specific.

## Statistical Testing

Friedman/Nemenyi is deferred for the conference version and should not block the main pipeline.

## Modeling Issues

- No known modeling issues have been identified at this stage.
- **Dependency check**: The presence of the `xgboost` library must be verified in the execution environment since modeling functions require it for pipeline runs.
- **Parameter configuration**: The current endpoint name, SMILES column name, and training parameters must not be hardcoded, as they are dynamically read from and controlled by `src/config/experiment_config.py`.

## Dimensionality Reduction Base Issues

- **No known issues**: No known issues exist for the DR base utility layer at this stage.
- **Method-specific runs**: PCA, UMAP, Autoencoder, and extended methods are implemented as individual run scripts, each handling their respective dependencies and configurations.

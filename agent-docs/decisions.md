# Decisions

## Research Decisions

- Use only one endpoint for the CONACIC paper: Absorption_Solubility_AqSolDB.
- Treat the task as regression.
- Use RMSE as the primary metric, controlled by `PRIMARY_METRIC` in `src/config/experiment_config.py`.
- Use MAE and R2 as secondary metrics, controlled by `METRICS` in `src/config/experiment_config.py`.
- Include runtime metrics.

## Experimental Decisions

- Use RepeatedKFold with 4 folds x 2 repeats.
- Use a shared dimensionality grid: [2, 4, 8, 16, 32, 64, 128].
- Do not create separate tuning scripts.
- Each method run script evaluates the full dimensionality grid.
- Avoid data leakage by fitting preprocessing and dimensionality reduction only on training folds.

## Conference Methods

- original
- pca
- umap
- autoencoder

## Extended Methods

- svd
- vae
- transformer_autoencoder

## Statistical Testing

- Friedman/Nemenyi is not mandatory for the conference version.
- It may be implemented later for the extended JCR version.

## Modeling and Evaluation Decisions

- XGBoost training utilities are decoupled from IO operations; they do not save artifacts
  (models, predictions, configs) directly. This keeps the modules reusable across pipelines.
- Evaluation metrics are configured globally via `src/config/experiment_config.py`.

## Dimensionality Reduction Decisions

- **Utility reuse**: Method-specific DR scripts must reuse common helpers from
  `src/dimensionality_reduction/base.py`.
- **Algorithm boundaries**: `base.py` must not implement any actual DR algorithm logic.
- **Original baseline**: The original baseline is treated as a representation method with no
  compression. It uses the full preprocessed descriptor set and does not iterate the
  dimensionality grid.

## Run Script Architecture Decisions

- `original_run.py` is the **reference template** for all subsequent method run scripts
  (pca_run.py, umap_run.py, autoencoder_run.py). Future scripts should follow the same
  module structure: `build_<method>_run_config`, `run_single_fold`, `aggregate_fold_results`,
  `run_<method>_baseline`, `main`.
- Run scripts own all output saving (config.json, fold_metrics.csv, summary_metrics.json,
  run.log) and the call to `register_run`. Modeling utilities remain artifact-free.
- `--max-folds` CLI flag is a required feature on all run scripts to support smoke testing.
- A comprehensive technical handover document (`agent-docs/technical-handover.md`) must be
  maintained as the primary onboarding reference for any new agent.

## Dimensionality Reduction Run Template

- `original_run.py` is the reference for baseline experiment structure.
- `pca_run.py` is the reference for dimensionality-reduction experiment structure and serves as the primary template.
- `umap_run.py` follows the exact same pattern as `pca_run.py`, fitting UMAP on training folds only and transforming test data.
- UMAP does not report or log explained variance, but instead reports parameters (`n_neighbors`, `min_dist`, `metric`) and fit/transform timings.
- Future DR methods should reuse the PCA/UMAP run pattern.
- Autoencoder runs use a dynamic monotonic encoder architecture and symmetric decoder based on the bottleneck size.
- Autoencoder supports 5 types: mlp, denoising, sparse, regularized (which acts as a contractive-like alias), and residual.
- EarlyStopping is used with validation split only on the training set to prevent leakage.


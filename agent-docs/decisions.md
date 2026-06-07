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

- XGBoost training utilities are decoupled from IO operations; they do not save artifacts (models, predictions, configs) directly. This keeps the modules reusable across different pipelines.
- Evaluation metrics are configured globally via `src/config/experiment_config.py`. The modeling logic dynamically resolves metrics at runtime based on these configuration keys.

## Dimensionality Reduction Decisions

- **Utility reuse**: Method-specific dimensionality reduction scripts (e.g. PCA, UMAP, Autoencoder) must reuse common helpers defined in `src/dimensionality_reduction/base.py` to validate shapes, compute compression metrics, structure output DataFrames, and generate run names consistently.
- **Algorithm boundaries**: `src/dimensionality_reduction/base.py` serves strictly as a helper utilities module; it must not implement any actual dimensionality reduction algorithm logic.
- **Original baseline**: The original baseline representation is treated logically as a "representation method" without actual dimensionality reduction. It is evaluated with the full preprocessed descriptor set. It does not iterate over the dimensionality grid since no compression is applied.

## Run Script Architecture Decisions

- Each run script (e.g. `original_run.py`, `pca_run.py`) is responsible for its own output saving, logging, and registry registration.
- Run scripts must be self-contained and executable independently.
- The `original_run.py` script serves as the reference template for all subsequent method run scripts.
- A comprehensive technical handover document (`agent-docs/technical-handover.md`) must be maintained as the primary onboarding reference for any new agent.

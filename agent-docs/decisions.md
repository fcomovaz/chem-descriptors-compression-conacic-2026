# Decisions

## Research Decisions

- Use only one endpoint for the CONACIC paper: Absorption_Solubility_AqSolDB.
- Treat the task as regression.
- Use RMSE as the primary metric, controlled by `PRIMARY_METRIC` in `src/config/experiment_config.py`.
- Use MAE and R² as secondary metrics, controlled by `METRICS` in `src/config/experiment_config.py`.
- Include runtime metrics.

## Experimental Decisions

- Use RepeatedKFold with 4 folds × 2 repeats.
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

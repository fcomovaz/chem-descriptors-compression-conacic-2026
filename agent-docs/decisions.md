# Decisions

## Research Decisions

- Use only one endpoint for the CONACIC paper: Absorption_Solubility_AqSolDB.
- Treat the task as regression.
- Use RMSE as the primary metric.
- Use MAE and R² as secondary metrics.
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


# Experiment Contract

## Core Rule

No data leakage is allowed.

## Target

- Endpoint: Absorption_Solubility_AqSolDB
- Task: regression

## Pipeline per Fold

For each fold/repeat:

1. Split train/test.
2. Fit preprocessing on train only.
3. Transform train and test.
4. Fit dimensionality reduction on train only.
5. Transform train and test.
6. Train XGBoost on train representation.
7. Evaluate on test representation.
8. Save metrics, timings, config, and logs.

## Active Methods

Conference methods:

- original
- pca
- umap
- autoencoder

Extended methods:

- svd
- vae
- transformer_autoencoder

## Dimensionality Grid

Use the same grid for dimensionality reduction methods:

```python
[2, 4, 8, 16, 32, 64, 128]
```
# Project Brief

## Objective

Evaluate how much RDKit molecular descriptors can be compressed without degrading predictive performance for molecular solubility.

## Dataset

- molecules_descriptors.csv (217 descriptors + SMILES)
- molecules_endpoints.csv (multiple endpoints)

## Selected Task

- Endpoint: Absorption_Solubility_AqSolDB
- Task: regression

## Methods (CONACIC scope)

- Original descriptors (214D after cleaning)
- PCA
- UMAP
- Autoencoder

## Future Methods

- TruncatedSVD
- Variational Autoencoder (VAE)
- Transformer Autoencoder

## Model

- XGBoost regression

## Metrics

- RMSE (primary)
- MAE
- R²
- Runtime (fit, transform, total)

## Evaluation

- Repeated K-Fold CV (4 folds × 2 repeats)


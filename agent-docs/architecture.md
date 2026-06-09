# Architecture

## Pipeline Overview

1. Load raw data
2. Select endpoint
3. Split data (CV)
4. Preprocessing (train-only fit)
	- Remove zero-variance
	- signed_log1p
	- standard scaling
5. Dimensionality reduction (train-only fit)
6. Train XGBoost
7. Evaluate metrics
8. Save outputs

## Design Principles

- No global state
- Each script is standalone
- Each run generates its own outputs
- Fully reproducible
- No data leakage allowed

## Folder Structure

- src/data → preprocessing and loading
- src/dimensionality_reduction → methods
- src/utils → logging, IO, reproducibility
- src/modeling → training and evaluation
- outputs/ → results and artifacts

## Implementation Status

- **Config Layer**: Completed (`src/config/`).
- **Data Layer**: Completed (`src/data/`).
- **Utility Layer**: Completed (`src/utils/`).
- **Modeling Layer**: Completed (`src/modeling/`).
- **Dimensionality Reduction Base Utilities**: Completed (`src/dimensionality_reduction/base.py`).
- **Original Baseline Script**: Completed (`src/dimensionality_reduction/original_run.py`).
  Serves as the reference template for baseline experiment structure.
- **PCA Run Script**: Completed (`src/dimensionality_reduction/pca_run.py`).
  Serves as the primary template for dimensionality-reduction method run scripts.
- **UMAP Run Script**: Completed (`src/dimensionality_reduction/umap_run.py`).
- **Next Target**: Smoke test for UMAP (`tests/smoke/test_umap_run.sh`).



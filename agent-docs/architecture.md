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
- src/modeling → training and evaluation
- src/utils → logging, IO, reproducibility
- outputs/ → results and artifacts


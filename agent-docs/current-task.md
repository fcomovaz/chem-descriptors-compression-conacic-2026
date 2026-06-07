# Current Task

## Status

Ready to implement the first end-to-end experiment script: `src/dimensionality_reduction/original_run.py`.

## Next Task: Original Baseline Run Script

Implement the runnable script [original_run.py](file:///d:/Publications/2025-05-CCE/code/src/dimensionality_reduction/original_run.py).

### Objectives

- Create the main entry point to evaluate XGBoost on the preprocessed original descriptor space.
- No dimensionality reduction is performed.
- Standard cross-validation folds loop should be executed sequentially, avoiding any data leakage.
- All experiment config parameters (endpoint columns, cross-validation parameters, evaluation metrics, random seeds, models hyperparameters) must be dynamically read from [experiment_config.py](file:///d:/Publications/2025-05-CCE/code/src/config/experiment_config.py).
- Paths must be resolved using [paths.py](file:///d:/Publications/2025-05-CCE/code/src/config/paths.py).
- Save metrics, configs, metadata and logging outputs under `outputs/runs/<run_id>/` and register the run using `src/utils/run_registry.py`.

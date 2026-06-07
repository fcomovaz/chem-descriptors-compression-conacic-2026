# Current Task

## Status

Completed: Implementation of the original descriptor baseline experiment script
(`src/dimensionality_reduction/original_run.py`).

## Completed Task Details

- [original_run.py](file:///d:/Publications/2025-05-CCE/code/src/dimensionality_reduction/original_run.py):
  End-to-end experiment script for the original uncompressed descriptor baseline.
  Functions implemented:
  - `build_original_run_config()` — builds config dict from `experiment_config.py`
  - `run_single_fold(...)` — leakage-safe fold execution (split → preprocess → train → evaluate)
  - `aggregate_fold_results(...)` — mean/std aggregation over folds
  - `run_original_baseline(...)` — full experiment loop with CLI options
  - `parse_args()` / `main()` — argparse CLI entry point
  CLI flags: `--max-folds`, `--save-predictions`, `--run-name`

All experiment values (endpoint, CV folds/repeats, seed, XGBoost params, metrics)
are read from [experiment_config.py](file:///d:/Publications/2025-05-CCE/code/src/config/experiment_config.py).
All paths are resolved via [paths.py](file:///d:/Publications/2025-05-CCE/code/src/config/paths.py).

## Next Recommended Task

Create `tests/smoke/test_original_run.sh` to smoke-test the original_run.py script
using `--max-folds 1` for a quick single-fold validation.

After that, implement `src/dimensionality_reduction/pca_run.py` using
`original_run.py` as the structural template.

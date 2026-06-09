# Technical Handover

This document serves as a comprehensive technical handover for the next software engineering agent continuing development on this reproducible research repository.

---

## 1. Executive Summary
The goal of this project is to evaluate the compression of RDKit molecular descriptors for solubility regression. We compare the prediction performance (using XGBoost regression) of uncompressed (original) descriptors against compressed representations (PCA, UMAP, and Autoencoder). The pipeline is designed to be highly modular, reproducible, and strictly leakage-safe under Repeated K-Fold Cross-Validation.

---

## 2. Current Project Status
The following project layers are fully implemented:
- **Config**: Centralized path management and global experiment parameter configurations.
- **Data**: Data loading, selected target endpoint extraction, repeated K-fold split generation, and feature preprocessing (zero-variance removal, `signed_log1p` transformation, standard scaling).
- **Utility**: Logger instantiation, timing tracking, safe serialization/deserialization for JSON/CSV/Pickle/Joblib, reproducibility seed configuration, and a centralized experiment run registry.
- **Modeling**: Standard regression evaluation metrics and standard XGBoost regressor training/prediction wrappers with runtime timing metadata tracking.
- **Dimensionality Reduction Base**: Validation of latent dimensions, calculation of compression ratios and percentages, standardized representation name builders, embedding array conversion to DataFrame, shape validation, and JSON metadata generation.
- **Original Baseline and PCA Run Scripts**: End-to-end CV pipelines implemented and verified.
- **UMAP Run Script**: End-to-end CV pipeline utilizing UMAP compression (`umap_run.py`) implemented.
- **Smoke Tests**: Shell scripts validating configuration, data, utilities, modeling, and DR base helper functionalities.

---

## 3. Recent Commit History
The repository history includes:
- `9246719` - add dimensionality reduction base smoke test
- `629b5aa` - add dimensionality reduction base utilities
- `31f8049` - add smoke tests and ignore generated artifacts
- `a242c75` - improve reproducibility logging and timing API
- `e7cf14b` - add modeling evaluation and xgboost utilities
- `4fb2ede` - add agentic driven coding docs
- `4ff0b7d` - add shared utility layer
- `1576942` - `__init__` files created
- `52d012a` - select endpoint file
- `25075aa` - split data file
- `f018bed` - load data file created
- `7d0b696` - added initial preprocessing
- `84ab01f` - initial experiment conditions
- `666e9c3` - global paths added - folder agnostic

---

## 4. Core Experiment Contract
To avoid data leakage, every representation pipeline must execute the following sequence for each fold and repeat of cross-validation:
1. **Load data**: Read raw descriptor and endpoint files.
2. **Select endpoint**: Filter target to the selected endpoint.
3. **Split data**: Perform CV split.
4. **Fit preprocessing**: Zero-variance removal and scaling parameters must be fitted on the train split only.
5. **Transform data**: Apply the fitted zero-variance selection, apply `signed_log1p` transform, and scale both the train split and test split independently using the train split parameters.
6. **Apply Representation**: Fit and transform dimensionality reduction (PCA, UMAP, Autoencoder) on the train split only. Transform the test split.
7. **Train XGBoost**: Fit the XGBoost regressor on the train representation.
8. **Evaluate**: Predict and record metrics on the test representation.
9. **Save outputs**: Commit artifacts and log outcomes for the run.

---

## 5. Source of Truth
- **`src/config/experiment_config.py`**: Controls the target endpoint (`TARGET_COLUMN`), cross-validation settings (`CV_N_SPLITS`, `CV_N_REPEATS`), random seeds, evaluation metrics (`METRICS`, `PRIMARY_METRIC`), dimensionality grid (`N_COMPONENTS_GRID`), and model hyperparameters. All scripts must load these values dynamically.
- **`src/config/paths.py`**: Controls all directory structures and resource paths. Hardcoding paths is strictly prohibited.
- **`agent-docs/`**: Holds architectural specifications, code standards, and contracts.

---

## 6. Important APIs and Interfaces

### Preprocessing (`src/data/preprocessing.py`)
- `fit_transform_preprocessed(X_train, y_train=None)`: Fit preprocessing pipelines on training splits and transform training features.
- `transform_preprocessed(X_test, preprocessor)`: Apply the fitted preprocessing pipeline to the test split.

### Model Training (`src/modeling/xgboost_train.py`)
- `train_predict_evaluate(X_train, y_train, X_test, y_test, params=None)`:
  - **Returns**: `(model, predictions, metrics, timings)`
  - **Type**: `Tuple[XGBRegressor, np.ndarray, Dict[str, float], Dict[str, float]]`
  - *Note*: Ensure you unpack this as a tuple.

### Timing (`src/utils/timing.py`)
- `Timer(name, logger_func)`: Can be used as a context manager:
  ```python
  with Timer("Model Training") as t:
      # execution code
  elapsed = t.elapsed_time
  ```
  Also supports `.start()` and `.stop()` methods manually.

### Run Registry (`src/utils/run_registry.py`)
- `register_run(run_id, method_name, metrics, config=None, metadata=None)`:
  - Appends or updates the run record in `outputs/metrics/experiment_registry.csv` and saves a detailed JSON metadata run record in `outputs/runs/<run_id>/metadata.json`.

### Dimensionality Reduction Base (`src/dimensionality_reduction/base.py`)
- `validate_n_components(n_components, n_features)`
- `get_compression_ratio(n_components, original_dim)`
- `get_compression_percentage(n_components, original_dim)`
- `build_representation_name(method_name, n_components=None)`
- `embedding_to_dataframe(embedding, prefix, index=None)`
- `validate_embedding_shape(embedding, expected_rows, expected_components)`
- `build_dr_metadata(method_name, n_components, original_dim, extra_metadata=None)`

---

## 7. Smoke Tests
Execute the following verification tests before committing changes to ensure no regression is introduced:
- `tests/smoke/test_config.sh`
- `tests/smoke/test_data.sh`
- `tests/smoke/test_utils.sh`
- `tests/smoke/test_modeling.sh`
- `tests/smoke/test_dr_base.sh`

---

## 8. Current Next Task
Verify UMAP run implementation using **`tests/smoke/test_umap_run.sh`**.


---

## 9. Expected Behavior of `original_run.py`
The script must:
1. **Initialize Logging & Seeds**: Configure logger and seeds from `experiment_config.py`.
2. **Setup Directories**: Ensure the output path structure is ready.
3. **Generate Run ID**: Create a run ID via `create_run_id("original")`.
4. **Load & Select Data**: Load features and endpoints, and filter down to the target endpoint.
5. **Cross-Validation Loop**:
   - Split using Repeated K-Fold.
   - Preprocess train splits, transform train and test splits.
   - For the "original" representation, the preprocessed descriptors are used directly (no dimension reduction).
   - Train and evaluate XGBoost utilizing `train_predict_evaluate`.
   - Record metrics and execution times.
6. **Aggregate Outcomes**: Compute summary statistics across all folds and repeats.
7. **Save Run Artifacts**: Save `config.json`, `metrics.json`, and run logs under `outputs/runs/<run_id>/`.
8. **Register Run**: Call `register_run` to log the run to the centralized experiment CSV.

---

## 10. Recommended Files to Read
Before beginning `original_run.py`, please inspect:
- **Handover & Contracts**: `agent-docs/technical-handover.md`, `agent-docs/experiment-contract.md`, `agent-docs/output-contract.md`, `agent-docs/coding-standards.md`, `agent-docs/review-checklist.md`.
- **Pipeline Configs**: `src/config/experiment_config.py`, `src/config/paths.py`.
- **Data Procedures**: `src/data/load_data.py`, `src/data/select_endpoint.py`, `src/data/split_data.py`, `src/data/preprocessing.py`.
- **Modeling & Wrappers**: `src/modeling/xgboost_train.py`, `src/modeling/evaluation.py`.
- **Utilities**: `src/utils/logging_utils.py`, `src/utils/io_utils.py`, `src/utils/run_registry.py`, `src/utils/timing.py`.
- **DR base**: `src/dimensionality_reduction/base.py`.

---

## 11. Known Risks / Issues
- **UMAP & Autoencoder Cost**: Future compression algorithms are computationally expensive; ensure quick configurations are checked if debugging.
- **TensorFlow Logging**: Seeding functions try to mute TensorFlow warnings; verify TF is optional in the env.
- **Git Ignoring**: The `outputs/` directory and any compiled files must never be committed to Git.
- **API Formats**: Double check function returns (e.g. `train_predict_evaluate` returns a tuple).

---

## 12. Recommended Git Workflow
- Always perform incremental, focused commits.
- Run smoke tests before checking in files.
- Inspect `git diff` output to verify no trailing debugging blocks or temporary lines are staged.

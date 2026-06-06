# Current Task

## Goal

Implement the shared utility layer required by all experiment run scripts.

## Current Repository State

The following files already exist and should be treated as baseline implementation:

- src/config/paths.py
- src/config/experiment_config.py
- src/data/preprocessing.py
- src/data/load_data.py
- src/data/select_endpoint.py
- src/data/split_data.py
- src/data/__init__.py

## Task

Implement the following utility modules:

- src/utils/logging_utils.py
- src/utils/timing.py
- src/utils/io_utils.py
- src/utils/run_registry.py
- src/utils/reproducibility.py
- src/utils/__init__.py

## Requirements

- Do not execute code.
- Only edit files listed under Allowed Files.
- Use English for code, comments, logs, and docstrings.
- Follow project contracts in agent-docs.
- Avoid hardcoded absolute paths.
- Use paths from src/config/paths.py.
- Each utility must be reusable by future run scripts.
- All utilities must be robust and lightweight.

## Allowed Files

- src/utils/logging_utils.py
- src/utils/timing.py
- src/utils/io_utils.py
- src/utils/run_registry.py
- src/utils/reproducibility.py
- src/utils/__init__.py

## Do Not Modify

- data/
- outputs/
- src/config/
- src/data/
- src/dimensionality_reduction/
- src/modeling/
- src/visualization/

## Acceptance Criteria

- logging_utils.py can create file and console loggers.
- timing.py provides a timer/context manager for runtime tracking.
- io_utils.py provides JSON, CSV, pickle/joblib, and directory helpers.
- run_registry.py creates unique run IDs and appends run metadata.
- reproducibility.py sets seeds for Python, NumPy, and TensorFlow if available.
- __init__.py exports the main utility functions.
- No code execution is required.


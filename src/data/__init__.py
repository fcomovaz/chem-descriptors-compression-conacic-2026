"""
Data package.

Utilities for:
- loading raw CSV files,
- selecting endpoint datasets,
- creating train/test and repeated K-Fold splits,
- preprocessing descriptors without data leakage.
"""

from src.data.load_data import (
    load_csv,
    load_descriptors,
    load_endpoints,
    load_raw_data,
)

from src.data.select_endpoint import (
    select_endpoint_dataset,
    select_default_endpoint_dataset,
)

from src.data.split_data import (
    create_repeated_kfold,
    iter_repeated_kfold_splits,
    get_train_test_from_indices,
    build_split_manifest,
    save_split_manifest,
    load_split_manifest,
    create_holdout_split,
)

from src.data.preprocessing import (
    PreprocessingArtifacts,
    signed_log1p_array,
    fit_preprocessor,
    transform_with_preprocessor,
    fit_transform_preprocessor,
    preprocess_train_test_split,
    preprocess_and_validate_train_test_split,
    validate_no_missing_or_infinite_values,
)

__all__ = [
    "load_csv",
    "load_descriptors",
    "load_endpoints",
    "load_raw_data",
    "select_endpoint_dataset",
    "select_default_endpoint_dataset",
    "create_repeated_kfold",
    "iter_repeated_kfold_splits",
    "get_train_test_from_indices",
    "build_split_manifest",
    "save_split_manifest",
    "load_split_manifest",
    "create_holdout_split",
    "PreprocessingArtifacts",
    "signed_log1p_array",
    "fit_preprocessor",
    "transform_with_preprocessor",
    "fit_transform_preprocessor",
    "preprocess_train_test_split",
    "preprocess_and_validate_train_test_split",
    "validate_no_missing_or_infinite_values",
]
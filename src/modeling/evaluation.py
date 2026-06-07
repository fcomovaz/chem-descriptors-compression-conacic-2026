"""
Regression evaluation utilities for molecular property prediction.
"""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config.experiment_config import METRICS as DEFAULT_METRICS


def rmse(y_true: Any, y_pred: Any) -> float:
    """
    Calculate the Root Mean Squared Error (RMSE).

    Parameters
    ----------
    y_true : array-like
        Ground truth (correct) target values.
    y_pred : array-like
        Estimated target values.

    Returns
    -------
    float
        The computed RMSE value.
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    if len(y_true_arr) != len(y_pred_arr):
        raise ValueError(
            f"Length mismatch: y_true has length {len(y_true_arr)}, y_pred has length {len(y_pred_arr)}."
        )

    return float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))


def evaluate_regression(
    y_true: Any, y_pred: Any, metrics: Optional[List[str]] = None
) -> Dict[str, float]:
    """
    Evaluate regression model performance using a set of metric names.

    Parameters
    ----------
    y_true : array-like
        Ground truth (correct) target values.
    y_pred : array-like
        Estimated target values.
    metrics : Optional[List[str]]
        List of metric names to calculate (e.g. ['rmse', 'mae', 'r2']).
        If None, reads from src/config/experiment_config.py.

    Returns
    -------
    Dict[str, float]
        Dictionary mapping metric name strings to their calculated float values.
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    if len(y_true_arr) != len(y_pred_arr):
        raise ValueError(
            f"Length mismatch: y_true has length {len(y_true_arr)}, y_pred has length {len(y_pred_arr)}."
        )

    if metrics is None:
        metrics = DEFAULT_METRICS

    evaluation_results = {}
    for metric_name in metrics:
        metric_key = metric_name.lower()
        if metric_key == "rmse":
            evaluation_results["rmse"] = rmse(y_true_arr, y_pred_arr)
        elif metric_key == "mae":
            evaluation_results["mae"] = float(
                mean_absolute_error(y_true_arr, y_pred_arr)
            )
        elif metric_key == "r2":
            evaluation_results["r2"] = float(
                r2_score(y_true_arr, y_pred_arr)
            )
        else:
            raise ValueError(
                f"Unsupported metric '{metric_name}' requested. Please choose from 'rmse', 'mae', or 'r2'."
            )

    return evaluation_results


def summarize_metrics(metrics_list: List[Dict[str, float]]) -> Dict[str, float]:
    """
    Summarize list of fold metrics dictionaries by calculating mean and standard deviation.

    Parameters
    ----------
    metrics_list : List[Dict[str, float]]
        List of dictionaries containing evaluation metrics per fold/repeat.

    Returns
    -------
    Dict[str, float]
        Dictionary of summarized metrics, with '_mean' and '_std' suffixes.
    """
    if not metrics_list:
        return {}

    summary = {}
    metric_keys = metrics_list[0].keys()

    for key in metric_keys:
        values = [m[key] for m in metrics_list if key in m]
        if values:
            summary[f"{key}_mean"] = float(np.mean(values))
            summary[f"{key}_std"] = float(np.std(values))

    return summary


def metrics_to_dataframe(metrics_list: List[Dict[str, float]]) -> pd.DataFrame:
    """
    Convert a list of metric dictionaries into a pandas DataFrame.

    Parameters
    ----------
    metrics_list : List[Dict[str, float]]
        List of dictionaries containing evaluation metrics.

    Returns
    -------
    pd.DataFrame
        DataFrame where columns represent the metric names and rows represent the runs.
    """
    return pd.DataFrame(metrics_list)

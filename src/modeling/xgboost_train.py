"""
XGBoost model training, prediction, and evaluation wrappers.
"""

import logging
import time
from typing import Any, Dict, Optional, Tuple
import numpy as np

# Try importing xgboost
try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    XGBRegressor = None
    HAS_XGBOOST = False

# Try importing pipeline timer utility
try:
    from src.utils.timing import Timer
    HAS_TIMER = True
except ImportError:
    HAS_TIMER = False

from src.config.experiment_config import XGBOOST_PARAMS as DEFAULT_XGBOOST_PARAMS
from src.modeling.evaluation import evaluate_regression

logger = logging.getLogger("pipeline.modeling")


def create_xgboost_regressor(
    params: Optional[Dict[str, Any]] = None
) -> "XGBRegressor":
    """
    Instantiate an XGBRegressor using configuration defaults and custom parameter overrides.

    Parameters
    ----------
    params : Optional[Dict[str, Any]]
        Key-value overrides for XGBRegressor arguments.

    Returns
    -------
    XGBRegressor
        Instantiated regressor.
    """
    if not HAS_XGBOOST:
        raise ImportError(
            "The 'xgboost' library is not installed. Please verify dependencies in requirements.txt."
        )

    # Merge configuration parameters with optional parameter overrides
    model_params = DEFAULT_XGBOOST_PARAMS.copy()
    if params is not None:
        model_params.update(params)

    return XGBRegressor(**model_params)


def train_xgboost_regressor(
    X_train: Any, y_train: Any, params: Optional[Dict[str, Any]] = None
) -> Tuple["XGBRegressor", float]:
    """
    Train an XGBRegressor on features and target, measuring training time.

    Parameters
    ----------
    X_train : array-like
        Training feature set.
    y_train : array-like
        Training target set.
    params : Optional[Dict[str, Any]]
        Key-value overrides for XGBRegressor arguments.

    Returns
    -------
    Tuple[XGBRegressor, float]
        A tuple containing:
        - Trained XGBRegressor model.
        - Training time in seconds.
    """
    model = create_xgboost_regressor(params)

    X_train_arr = np.asarray(X_train)
    y_train_arr = np.asarray(y_train)

    logger.info(
        f"Training XGBoost model on train features shape {X_train_arr.shape} "
        f"and target shape {y_train_arr.shape}."
    )

    if HAS_TIMER:
        with Timer("XGBoost training") as timer:
            model.fit(X_train_arr, y_train_arr)
        fit_time = timer.elapsed_time if timer.elapsed_time is not None else 0.0
    else:
        start_time = time.perf_counter()
        model.fit(X_train_arr, y_train_arr)
        fit_time = time.perf_counter() - start_time

    logger.info(f"XGBoost model training completed in {fit_time:.4f} seconds.")
    return model, fit_time


def predict_regression(
    model: "XGBRegressor", X_test: Any
) -> Tuple[np.ndarray, float]:
    """
    Make predictions using a trained XGBRegressor, measuring prediction time.

    Parameters
    ----------
    model : XGBRegressor
        Trained regressor model.
    X_test : array-like
        Test feature set.

    Returns
    -------
    Tuple[np.ndarray, float]
        A tuple containing:
        - Predicted target values array.
        - Prediction time in seconds.
    """
    if not HAS_XGBOOST:
        raise ImportError("The 'xgboost' library is not installed.")

    X_test_arr = np.asarray(X_test)
    logger.info(f"Predicting targets for test shape {X_test_arr.shape}.")

    if HAS_TIMER:
        with Timer("XGBoost prediction") as timer:
            predictions = model.predict(X_test_arr)
        pred_time = timer.elapsed_time if timer.elapsed_time is not None else 0.0
    else:
        start_time = time.perf_counter()
        predictions = model.predict(X_test_arr)
        pred_time = time.perf_counter() - start_time

    return predictions, pred_time


def train_predict_evaluate(
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple["XGBRegressor", np.ndarray, Dict[str, float], Dict[str, float]]:
    """
    Fit XGBRegressor on training data, predict on test data, and evaluate metrics.

    Parameters
    ----------
    X_train : array-like
        Train feature set.
    y_train : array-like
        Train target set.
    X_test : array-like
        Test feature set.
    y_test : array-like
        Test target set.
    params : Optional[Dict[str, Any]]
        Optional XGBRegressor parameter overrides.

    Returns
    -------
    Tuple[XGBRegressor, np.ndarray, Dict[str, float], Dict[str, float]]
        A tuple containing:
        - Trained model.
        - Test predictions.
        - Dictionary of evaluation metrics.
        - Dictionary of timing values ('fit_time', 'predict_time', 'total_time').
    """
    model, fit_time = train_xgboost_regressor(X_train, y_train, params)
    predictions, pred_time = predict_regression(model, X_test)
    metrics = evaluate_regression(y_test, predictions)

    timings = {
        "fit_time": fit_time,
        "predict_time": pred_time,
        "total_time": fit_time + pred_time,
    }

    return model, predictions, metrics, timings

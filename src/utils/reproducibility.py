"""
Reproducibility utilities for configuring deterministic random seeds.
"""

import logging
import os
import random

logger = logging.getLogger("pipeline.reproducibility")


def set_seeds(seed: int = 42) -> None:
    """
    Set seeds for Python, NumPy, and TensorFlow if available.

    Parameters
    ----------
    seed : int
        The seed value to use for reproducibility.
    """
    # 1. Python built-in random seed
    random.seed(seed)

    # 2. NumPy random seed if installed
    try:
        import numpy as np

        np.random.seed(seed)
        logger.info("NumPy random seed set.")
    except ImportError:
        logger.debug("NumPy not found. Skipping NumPy seed setting.")

    # 3. Hash seed
    os.environ["PYTHONHASHSEED"] = str(seed)

    # 4. TensorFlow random seed if installed
    try:
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # Suppress TensorFlow warnings
        # Optional deterministic ops configurations
        os.environ["TF_DETERMINISTIC_OPS"] = "1"
        os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
        
        import tensorflow as tf

        tf.random.set_seed(seed)
        logger.info("TensorFlow random seed and deterministic flags set.")
    except ImportError:
        logger.debug("TensorFlow not found. Skipping TensorFlow seed setting.")

    logger.info(f"Reproducibility seeds set to {seed}.")

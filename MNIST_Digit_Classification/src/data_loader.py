"""Module for loading the MNIST dataset.

This module provides functionality to load the MNIST dataset from TensorFlow's
keras datasets and log relevant shape and type information.
"""

import logging
from typing import Tuple
import numpy as np
from tensorflow.keras.datasets import mnist

# Setup logger
logger = logging.getLogger(__name__)


def load_mnist_data() -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """Loads the raw MNIST dataset from TensorFlow Keras datasets.

    Returns:
        Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
            A tuple of training data (x_train, y_train) and test data (x_test, y_test).

    Raises:
        RuntimeError: If the dataset fails to load.

    Explanation (Professor Mode):
    ┌─────────────────────────────┐
    │ 📌 WHAT IT DOES             │ Loads raw MNIST training/testing image arrays and their labels.
    │ ❓ WHY IT'S NEEDED          │ Serves as the entry point of our pipeline, retrieving the standard benchmark dataset.
    │ 📥 INPUT                    │ None
    │ 📤 OUTPUT                   │ Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]] of shape ((60000, 28, 28), (60000,)), ((10000, 28, 28), (10000,))
    │ ⏱ TIME COMPLEXITY           │ O(1) (Network download on first run, cached locally in ~/.keras/datasets/ thereafter)
    │ 🔢 MATHEMATICAL INTUITION   │ Retrieves a tensor X ∈ ℝ^{N × H × W} and target vector Y ∈ {0..9}^N.
    │ 🌍 REAL-WORLD ANALOGY       │ Opening a package of handwritten envelopes before sorting them.
    └─────────────────────────────┘
    """
    logger.info("Loading MNIST dataset from tensorflow.keras.datasets...")
    try:
        (x_train, y_train), (x_test, y_test) = mnist.load_data()
        logger.info("Successfully loaded MNIST dataset.")
        logger.info(f"x_train shape: {x_train.shape}, y_train shape: {y_train.shape}")
        logger.info(f"x_test shape: {x_test.shape}, y_test shape: {y_test.shape}")
        return (x_train, y_train), (x_test, y_test)
    except Exception as e:
        logger.error(f"Failed to load MNIST dataset: {e}")
        raise RuntimeError("Failed to load MNIST dataset.") from e

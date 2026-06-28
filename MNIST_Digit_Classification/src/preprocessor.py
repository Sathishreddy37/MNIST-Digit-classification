"""Module for preprocessing MNIST dataset images and labels.

This module provides functions to normalize, reshape, cast, and one-hot encode
raw image and label data for consumption by the CNN model.
"""

import logging
from typing import Tuple
import numpy as np
from tensorflow.keras.utils import to_categorical

# Setup logger
logger = logging.getLogger(__name__)

# Constants to avoid magic numbers
PIXEL_MAX = 255.0
NUM_CLASSES = 10
IMAGE_HEIGHT = 28
IMAGE_WIDTH = 28
IMAGE_CHANNELS = 1


def preprocess_features(x: np.ndarray) -> np.ndarray:
    """Preprocesses raw image arrays by casting, normalizing, and reshaping.

    Args:
        x (np.ndarray): Raw grayscale images of shape (N, 28, 28).

    Returns:
        np.ndarray: Preprocessed images of shape (N, 28, 28, 1) and dtype float32.

    Explanation (Professor Mode):
    ┌─────────────────────────────┐
    │ 📌 WHAT IT DOES             │ Normalizes pixel values to [0.0, 1.0], casts to float32, and adds a channel dimension.
    │ ❓ WHY IT'S NEEDED          │ Speeds up gradient convergence, prevents numerical overflow, and satisfies Keras Conv2D shape expectations.
    │ 📥 INPUT                    │ x: np.ndarray of shape (N, 28, 28)
    │ 📤 OUTPUT                   │ np.ndarray of shape (N, 28, 28, 1) and dtype float32
    │ ⏱ TIME COMPLEXITY           │ O(N * H * W) where N is the number of images.
    │ 🔢 MATHEMATICAL INTUITION   │ x_norm = x / 255.0, mapping values from ℤ:[0, 255] to ℝ:[0.0, 1.0].
    │ 🌍 REAL-WORLD ANALOGY       │ Shrinking a giant blueprint to a standard 1:1 scale so it fits on any desk.
    └─────────────────────────────┘
    """
    logger.info("Preprocessing image features...")
    
    # Step 1: Cast to float32 (wastes less memory than float64, runs faster on GPUs)
    x_float = x.astype(np.float32)
    
    # Step 2: Normalize to [0.0, 1.0] (prevents exploding gradients and stabilizes training)
    x_normalized = x_float / PIXEL_MAX
    
    # Step 3: Reshape to include channel dimension (Conv2D expects 4D tensor: batch, height, width, channels)
    x_reshaped = np.expand_dims(x_normalized, axis=-1)
    
    logger.info(f"Feature preprocessing complete. Final shape: {x_reshaped.shape}, dtype: {x_reshaped.dtype}")
    return x_reshaped


def preprocess_labels(y: np.ndarray) -> np.ndarray:
    """One-hot encodes integer labels.

    Args:
        y (np.ndarray): Integer labels of shape (N,).

    Returns:
        np.ndarray: One-hot encoded labels of shape (N, 10).

    Explanation (Professor Mode):
    ┌─────────────────────────────┐
    │ 📌 WHAT IT DOES             │ Converts integer labels (e.g., 3) into a binary class matrix (one-hot vectors).
    │ ❓ WHY IT'S NEEDED          │ Prevents the model from assuming ordinal relationships between digits during categorical cross-entropy loss computation.
    │ 📥 INPUT                    │ y: np.ndarray of shape (N,)
    │ 📤 OUTPUT                   │ np.ndarray of shape (N, 10)
    │ ⏱ TIME COMPLEXITY           │ O(N * K) where K is the number of classes (10).
    │ 🔢 MATHEMATICAL INTUITION   │ y_one_hot = [I(y = c) for c ∈ 0..9], where I is the indicator function.
    │ 🌍 REAL-WORLD ANALOGY       │ Sorting items into labeled boxes instead of piling them in a numbered line.
    └─────────────────────────────┘
    """
    logger.info("Preprocessing labels (One-hot encoding)...")
    y_one_hot = to_categorical(y, num_classes=NUM_CLASSES)
    logger.info(f"Label preprocessing complete. Final shape: {y_one_hot.shape}, dtype: {y_one_hot.dtype}")
    return y_one_hot


def preprocess_pipeline(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, y_test: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Orchestrates the preprocessing pipeline for both training and test datasets.

    Args:
        x_train (np.ndarray): Raw training images.
        y_train (np.ndarray): Raw training labels.
        x_test (np.ndarray): Raw test images.
        y_test (np.ndarray): Raw test labels.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            Preprocessed (x_train, y_train, x_test, y_test).
    """
    logger.info("Executing full preprocessing pipeline...")
    x_train_proc = preprocess_features(x_train)
    x_test_proc = preprocess_features(x_test)
    y_train_proc = preprocess_labels(y_train)
    y_test_proc = preprocess_labels(y_test)
    return x_train_proc, y_train_proc, x_test_proc, y_test_proc

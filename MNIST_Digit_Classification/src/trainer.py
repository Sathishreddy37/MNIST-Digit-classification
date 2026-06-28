"""Module for training the compiled CNN model.

This module handles the training loop, sets up early stopping and model checkpoints,
and logs training progress.
"""

import os
import logging
import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, History

# Setup logger
logger = logging.getLogger(__name__)

# Default constants
DEFAULT_EPOCHS = 15
DEFAULT_BATCH_SIZE = 64
DEFAULT_VAL_SPLIT = 0.2
DEFAULT_PATIENCE = 3
MODEL_DIR = "models"
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "mnist_model.h5")


def train_model(
    model: Sequential,
    x_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    validation_split: float = DEFAULT_VAL_SPLIT,
    patience: int = DEFAULT_PATIENCE
) -> History:
    """Trains the CNN model on the provided dataset.

    Args:
        model (Sequential): The compiled Keras model.
        x_train (np.ndarray): Preprocessed training features.
        y_train (np.ndarray): Preprocessed training labels.
        epochs (int): Number of training epochs.
        batch_size (int): Batch size for gradient updates.
        validation_split (float): Percentage of data to use for validation.
        patience (int): Early stopping patience.

    Returns:
        History: The Keras History object containing training history.

    Explanation (Professor Mode):
    ┌─────────────────────────────┐
    │ 📌 WHAT IT DOES             │ Runs the gradient descent training loop with early stopping and checkpointing.
    │ ❓ WHY IT'S NEEDED          │ To optimize model weights by backpropagating loss gradients over multiple epochs.
    │ 📥 INPUT                    │ model: Sequential, x_train: np.ndarray, y_train: np.ndarray, epochs/batch_size/val_split/patience
    │ 📤 OUTPUT                   │ History: Keras training history containing loss and metric values per epoch
    │ ⏱ TIME COMPLEXITY           │ O(E * N / B * C) where E=epochs, N=samples, B=batch_size, C=flops per batch
    │ 🔢 MATHEMATICAL INTUITION   │ Iterative minimization of loss function via backpropagation: w_t = w_{t-1} - η ∇ L(w_{t-1}).
    │ 🌍 REAL-WORLD ANALOGY       │ Reading a textbook chapter-by-chapter (epochs) and taking mini-quizzes (batches) to check understanding.
    └─────────────────────────────┘
    """
    logger.info("Starting model training...")
    logger.info(f"Hyperparameters: Epochs={epochs}, Batch Size={batch_size}, "
                f"Val Split={validation_split}, EarlyStopping Patience={patience}")
    
    # Ensure models directory exists
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Setup EarlyStopping callback
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=patience,
        restore_best_weights=True,
        verbose=1
    )
    
    # Setup ModelCheckpoint callback to save the best model
    model_checkpoint = ModelCheckpoint(
        filepath=BEST_MODEL_PATH,
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )
    
    # Train the model
    try:
        history = model.fit(
            x_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stopping, model_checkpoint],
            verbose=1
        )
        logger.info("Model training completed successfully.")
        logger.info(f"Best model saved to {BEST_MODEL_PATH}")
        return history
    except Exception as e:
        logger.error(f"Error occurred during model training: {e}")
        raise

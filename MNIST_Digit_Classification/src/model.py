"""Module for building and compiling the CNN architecture.

This module defines the CNN layers, compiles the model with Adam and
categorical crossentropy, and logs model structural information.
"""

import logging
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# Setup logger
logger = logging.getLogger(__name__)

# Constants to avoid magic numbers
INPUT_SHAPE = (28, 28, 1)
NUM_CLASSES = 10
CONV1_FILTERS = 32
CONV2_FILTERS = 64
KERNEL_SIZE = (3, 3)
POOL_SIZE = (2, 2)
DROPOUT_CONV = 0.25
DROPOUT_DENSE = 0.5
DENSE_UNITS = 128
DEFAULT_LEARNING_RATE = 0.001


def build_cnn_model() -> Sequential:
    """Constructs the Convolutional Neural Network (CNN) architecture.

    Returns:
        Sequential: The uncompiled Keras Sequential model.

    Explanation (Professor Mode):
    ┌─────────────────────────────┐
    │ 📌 WHAT IT DOES             │ Builds a sequential CNN with two conv-pool blocks, dropout, and a dense classification head.
    │ ❓ WHY IT'S NEEDED          │ To extract spatial hierarchies of features (edges, curves, shapes) and map them to digit classes.
    │ 📥 INPUT                    │ None
    │ 📤 OUTPUT                   │ Sequential: Keras model with input shape (28, 28, 1) and output shape (10,)
    │ ⏱ TIME COMPLEXITY           │ O(P) where P is the number of trainable parameters (approx. 220,000 parameters).
    │ 🔢 MATHEMATICAL INTUITION   │ Composes functions: f_L ∘ ... ∘ f_1(X) where f_i are convolutions, pooling, or activations.
    │ 🌍 REAL-WORLD ANALOGY       │ A hierarchical assembly line: first workers find lines, next find shapes, last makes the final decision.
    └─────────────────────────────┘
    """
    logger.info("Building CNN model architecture...")
    model = Sequential([
        # Block 1: Conv2D + MaxPooling
        Conv2D(
            filters=CONV1_FILTERS,
            kernel_size=KERNEL_SIZE,
            activation='relu',
            input_shape=INPUT_SHAPE,
            name='conv2d_1'
        ),
        MaxPooling2D(pool_size=POOL_SIZE, name='max_pooling2d_1'),

        # Block 2: Conv2D + MaxPooling
        Conv2D(
            filters=CONV2_FILTERS,
            kernel_size=KERNEL_SIZE,
            activation='relu',
            name='conv2d_2'
        ),
        MaxPooling2D(pool_size=POOL_SIZE, name='max_pooling2d_2'),
        
        # Regularization
        Dropout(rate=DROPOUT_CONV, name='dropout_1'),

        # Classification Head
        Flatten(name='flatten'),
        
        Dense(units=DENSE_UNITS, activation='relu', name='dense_1'),
        
        Dropout(rate=DROPOUT_DENSE, name='dropout_2'),
        
        Dense(units=NUM_CLASSES, activation='softmax', name='output')
    ])
    
    logger.info("Successfully constructed CNN model.")
    return model


def compile_model(model: Sequential, learning_rate: float = DEFAULT_LEARNING_RATE) -> Sequential:
    """Compiles the CNN model with Adam optimizer and Categorical Crossentropy loss.

    Args:
        model (Sequential): The Keras model to compile.
        learning_rate (float): Learning rate for the Adam optimizer.

    Returns:
        Sequential: The compiled Keras model.

    Explanation (Professor Mode):
    ┌─────────────────────────────┐
    │ 📌 WHAT IT DOES             │ Binds the model with the Adam optimizer, Categorical Crossentropy loss, and Accuracy metric.
    │ ❓ WHY IT'S NEEDED          │ Prepares the model for training by defining the loss function, optimizer, and metrics.
    │ 📥 INPUT                    │ model: Sequential, learning_rate: float
    │ 📤 OUTPUT                   │ Sequential (compiled)
    │ ⏱ TIME COMPLEXITY           │ O(1) (configuration step)
    │ 🔢 MATHEMATICAL INTUITION   │ Sets up the objective function L = -Σ y_i log(y_pred_i) and optimization step θ = θ - η * v_t_adapted.
    │ 🌍 REAL-WORLD ANALOGY       │ Setting the rules of the exam and choosing the study method (Adam) before starting to study.
    └─────────────────────────────┘
    """
    logger.info(f"Compiling model with Adam (lr={learning_rate}) and Categorical Crossentropy loss...")
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    logger.info("Model compilation complete.")
    return model

"""Main orchestration script for the MNIST Digit Classification project.

This script provides a command-line interface to run the end-to-end pipeline:
loading data, preprocessing, training, evaluating, and running inference.
"""

import os
import argparse
import logging
from typing import Dict, Any

from src.data_loader import load_mnist_data
from src.preprocessor import preprocess_pipeline
from src.model import build_cnn_model, compile_model
from src.trainer import train_model
from src.evaluator import evaluate_model, generate_visualization_suite
from src.predictor import predict_image

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("pipeline.log", mode='w')
    ]
)
logger = logging.getLogger(__name__)

# Constants
DEFAULT_MODEL_PATH = "models/mnist_model.h5"


def run_pipeline(mode: str, image_path: str = None) -> None:
    """Orchestrates the entire machine learning pipeline based on the selected mode.

    Args:
        mode (str): The execution mode ('train', 'evaluate', or 'predict').
        image_path (str, optional): Path to an image for prediction. Defaults to None.

    Explanation (Professor Mode):
    ┌─────────────────────────────┐
    │ 📌 WHAT IT DOES             │ Triggers training, evaluation, or inference depending on command-line arguments.
    │ ❓ WHY IT'S NEEDED          │ Acts as the central nervous system of our project, tying all modular components together.
    │ 📥 INPUT                    │ mode: str, image_path: str
    │ 📤 OUTPUT                   │ None (Saves models, plots, or logs output)
    │ ⏱ TIME COMPLEXITY           │ O(Train) for training, O(Eval) for evaluation, O(1) for prediction.
    │ 🔢 MATHEMATICAL INTUITION   │ Coordinates data flow from raw space X_raw to representation space X_proc to output Y_pred.
    │ 🌍 REAL-WORLD ANALOGY       │ The director of a theater play, cueing the actors (modules) at the right moments.
    └─────────────────────────────┘
    """
    logger.info(f"Pipeline started in mode: {mode}")
    
    if mode == 'train':
        # 1. Load Data
        (x_train, y_train), (x_test, y_test) = load_mnist_data()
        
        # 2. Preprocess Data
        x_train_proc, y_train_proc, x_test_proc, y_test_proc = preprocess_pipeline(
            x_train, y_train, x_test, y_test
        )
        
        # 3. Build and Compile Model
        model = build_cnn_model()
        model = compile_model(model)
        
        # 4. Train Model
        history = train_model(model, x_train_proc, y_train_proc)
        
        # 5. Evaluate and Plot
        loss, acc, cm, report, top_confused = evaluate_model(model, x_test_proc, y_test_proc)
        generate_visualization_suite(history, model, x_test_proc, y_test_proc, cm, report)
        
        logger.info("End-to-end training pipeline completed successfully.")
        
    elif mode == 'evaluate':
        # Check if model exists
        if not os.path.exists(DEFAULT_MODEL_PATH):
            logger.error(f"Saved model not found at {DEFAULT_MODEL_PATH}. Please train the model first.")
            return
            
        from tensorflow.keras.models import load_model
        model = load_model(DEFAULT_MODEL_PATH)
        
        # Load and preprocess test data
        _, (x_test, y_test) = load_mnist_data()
        from src.preprocessor import preprocess_features, preprocess_labels
        x_test_proc = preprocess_features(x_test)
        y_test_proc = preprocess_labels(y_test)
        
        # Evaluate
        loss, acc, cm, report, top_confused = evaluate_model(model, x_test_proc, y_test_proc)
        
        # Mock history to allow visualization suite plotting
        class MockHistory:
            def __init__(self):
                self.history = {'accuracy': [acc], 'loss': [loss]}
        history = MockHistory()
        
        generate_visualization_suite(history, model, x_test_proc, y_test_proc, cm, report)
        logger.info("Evaluation completed successfully.")
        
    elif mode == 'predict':
        if not image_path:
            logger.error("Please provide an image path using --image argument in predict mode.")
            return
            
        if not os.path.exists(DEFAULT_MODEL_PATH):
            logger.error(f"Saved model not found at {DEFAULT_MODEL_PATH}. Please train the model first.")
            return
            
        result = predict_image(image_path, DEFAULT_MODEL_PATH)
        print("\n" + "="*40)
        print("           INFERENCE RESULT           ")
        print("="*40)
        print(f"Predicted Digit : {result['digit']}")
        print(f"Confidence      : {result['confidence'] * 100:.2f}%")
        print("-"*40)
        print("Class Probabilities:")
        for digit, prob in enumerate(result['all_probabilities']):
            bar = '#' * int(prob * 20)
            print(f"Digit {digit}: {prob:.4f} {bar}")
        print("="*40 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MNIST Digit Classification Pipeline")
    parser.add_argument(
        '--mode',
        type=str,
        required=True,
        choices=['train', 'evaluate', 'predict'],
        help="Execution mode: 'train' to train the model, 'evaluate' to evaluate, 'predict' to run inference on an image."
    )
    parser.add_argument(
        '--image',
        type=str,
        help="Path to the image file for prediction (required in 'predict' mode)."
    )
    
    args = parser.parse_args()
    run_pipeline(mode=args.mode, image_path=args.image)

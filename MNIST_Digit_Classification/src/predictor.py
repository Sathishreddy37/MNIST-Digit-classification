"""Module for running inference on arbitrary external images.

This module implements the image preprocessing pipeline (loading, grayscaling,
resizing, inverting, and normalizing) and runs model prediction.
"""

import logging
from typing import Dict, Any, List
import numpy as np
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model

# Setup logger
logger = logging.getLogger(__name__)

# Constants
TARGET_SIZE = (28, 28)
PIXEL_MAX = 255.0
BACKGROUND_THRESHOLD = 127.0


def predict_image(image_path: str, model_path: str) -> Dict[str, Any]:
    """Loads an external image, preprocesses it to match MNIST, and predicts the digit.

    Args:
        image_path (str): Path to the input image file.
        model_path (str): Path to the saved Keras model file (.h5).

    Returns:
        Dict[str, Any]: A dictionary containing:
            - "digit" (int): The predicted digit class.
            - "confidence" (float): The prediction probability (0.0 to 1.0).
            - "all_probabilities" (List[float]): Probabilities for all 10 classes.

    Explanation (Professor Mode):
    ┌─────────────────────────────┐
    │ 📌 WHAT IT DOES             │ Loads an image, converts to grayscale, resizes to 28x28, inverts if white background, normalizes, and runs prediction.
    │ ❓ WHY IT'S NEEDED          │ Acts as the inference gateway, transforming arbitrary real-world inputs into the exact shape expected by the model.
    │ 📥 INPUT                    │ image_path: str, model_path: str
    │ 📤 OUTPUT                   │ Dict[str, Any] with keys "digit", "confidence", and "all_probabilities"
    │ ⏱ TIME COMPLEXITY           │ O(H * W) for image processing + O(P) for model inference (very fast, <15ms).
    │ 🔢 MATHEMATICAL INTUITION   │ y_pred = argmax(f(X_processed)), where X_processed is inverted and scaled to [0, 1]^1x28x28x1.
    │ 🌍 REAL-WORLD ANALOGY       │ Resizing and translating a photo to fit the exact dimensions of a passport photo scanner.
    └─────────────────────────────┘
    """
    logger.info(f"Loading image from: {image_path}")
    
    # 1. Load image using PIL
    img = Image.open(image_path)
    
    # 2. Convert to grayscale
    img_gray = img.convert('L')
    
    # 3. Resize to 28x28
    img_resized = img_gray.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
    
    # 4. Invert if background is white
    img_array = np.array(img_resized)
    mean_pixel = np.mean(img_array)
    if mean_pixel > BACKGROUND_THRESHOLD:
        logger.info("Detected light background. Inverting image colors to match MNIST...")
        img_processed = ImageOps.invert(img_resized)
        img_array = np.array(img_processed)
    else:
        logger.info("Detected dark background. No color inversion needed.")
        img_processed = img_resized
        
    # 5. Normalize and reshape to (1, 28, 28, 1)
    img_normalized = img_array.astype(np.float32) / PIXEL_MAX
    img_tensor = np.expand_dims(img_normalized, axis=(0, -1))
    
    # 6. Load model and predict
    logger.info(f"Loading model from: {model_path}")
    model = load_model(model_path)
    
    logger.info("Running model prediction...")
    prediction_probs = model.predict(img_tensor, verbose=0)[0]
    
    predicted_digit = int(np.argmax(prediction_probs))
    confidence = float(prediction_probs[predicted_digit])
    all_probs_list = [float(p) for p in prediction_probs]
    
    result = {
        "digit": predicted_digit,
        "confidence": confidence,
        "all_probabilities": all_probs_list
    }
    
    logger.info(f"Prediction result: Digit {predicted_digit} with {confidence*100:.2f}% confidence.")
    return result

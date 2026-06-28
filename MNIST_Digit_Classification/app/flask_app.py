"""Flask REST API for real-time MNIST digit classification.

This module provides a POST '/predict' endpoint that accepts base64-encoded images
or file uploads, processes them, and returns predictions in JSON format.
"""

import os
import io
import base64
import logging
from typing import Dict, Any, Tuple
from PIL import Image, ImageOps
import numpy as np
from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Resolve model path relative to the script location
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "models", "mnist_model.h5"))
TARGET_SIZE = (28, 28)
PIXEL_MAX = 255.0
BACKGROUND_THRESHOLD = 127.0

# Global variable for the loaded model
model = None


def get_model() -> Any:
    """Loads and returns the compiled CNN model from disk (lazy singleton).

    Returns:
        Any: The loaded Keras model.
    """
    global model
    if model is None:
        logger.info(f"Loading Keras model from {MODEL_PATH}...")
        model = load_model(MODEL_PATH)
        logger.info("Model loaded successfully.")
    return model


def preprocess_pil_image(img: Image.Image) -> np.ndarray:
    """Preprocesses a PIL Image to match the MNIST input requirements.

    Args:
        img (Image.Image): Raw PIL Image.

    Returns:
        np.ndarray: Preprocessed image tensor of shape (1, 28, 28, 1).

    Explanation (Professor Mode):
    ┌─────────────────────────────┐
    │ 📌 WHAT IT DOES             │ Converts a PIL Image to grayscale, resizes to 28x28, inverts if light-colored, and scales pixels.
    │ ❓ WHY IT'S NEEDED          │ Standardizes any user-uploaded image to the exact format the CNN was trained on.
    │ 📥 INPUT                    │ img: Image.Image
    │ 📤 OUTPUT                   │ np.ndarray of shape (1, 28, 28, 1) and dtype float32
    │ ⏱ TIME COMPLEXITY           │ O(H * W) where H, W are image dimensions (typically very fast).
    │ 🔢 MATHEMATICAL INTUITION   │ Normalizes input space: X_tensor = (X_gray_resized / 255.0), optionally inverting.
    │ 🌍 REAL-WORLD ANALOGY       │ Resizing and passport-cropping a photo to fit the exact dimensions of an identity card.
    └─────────────────────────────┘
    """
    # Convert to grayscale
    img_gray = img.convert('L')
    
    # Resize to 28x28
    img_resized = img_gray.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
    
    # Invert if background is white
    img_array = np.array(img_resized)
    mean_pixel = np.mean(img_array)
    if mean_pixel > BACKGROUND_THRESHOLD:
        logger.info("Detected light background. Inverting image colors to match MNIST...")
        img_processed = ImageOps.invert(img_resized)
        img_array = np.array(img_processed)
    else:
        img_processed = img_resized
        
    # Normalize and reshape
    img_normalized = img_array.astype(np.float32) / PIXEL_MAX
    img_tensor = np.expand_dims(img_normalized, axis=(0, -1))
    return img_tensor


@app.route('/predict', methods=['POST'])
def predict() -> Tuple[Any, int]:
    """POST endpoint to classify a handwritten digit image.

    Accepts:
        - JSON payload with "image" key containing a base64 encoded string.
        - Multipart/form-data with an "image" file upload.

    Returns:
        Tuple[Any, int]: JSON response and HTTP status code.

    Curl Examples:
        1. Testing with a file:
           curl -X POST -F "image=@digit.png" http://127.0.0.1:5000/predict

        2. Testing with base64:
           curl -X POST -H "Content-Type: application/json" -d "{\"image\": \"<base64_string>\"}" http://127.0.0.1:5000/predict
    """
    logger.info("Received prediction request.")
    
    try:
        img_bytes = None
        
        # 1. Parse input
        if request.is_json:
            data = request.get_json()
            if "image" not in data:
                return jsonify({"error": "Missing 'image' key in JSON payload"}), 400
            base64_str = data["image"]
            if "," in base64_str:
                base64_str = base64_str.split(",")[1]
            img_bytes = base64.b64decode(base64_str)
        elif 'image' in request.files:
            file = request.files['image']
            img_bytes = file.read()
        else:
            return jsonify({"error": "No image provided. Use JSON with 'image' (base64) or upload a file with key 'image'"}), 400
            
        # 2. Convert bytes to PIL Image
        img = Image.open(io.BytesIO(img_bytes))
        
        # 3. Preprocess Image
        img_tensor = preprocess_pil_image(img)
        
        # 4. Run Inference
        model_instance = get_model()
        prediction_probs = model_instance.predict(img_tensor, verbose=0)[0]
        
        predicted_digit = int(np.argmax(prediction_probs))
        confidence = float(prediction_probs[predicted_digit])
        all_probs_list = [float(p) for p in prediction_probs]
        
        response = {
            "success": True,
            "digit": predicted_digit,
            "confidence": confidence,
            "probabilities": all_probs_list
        }
        
        logger.info(f"Successfully predicted digit {predicted_digit} with {confidence*100:.2f}% confidence.")
        return jsonify(response), 200
        
    except Exception as e:
        logger.error(f"Error processing request: {e}", exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/health', methods=['GET'])
def health() -> Tuple[Any, int]:
    """Simple health check endpoint."""
    try:
        get_model()
        return jsonify({"status": "healthy", "model_loaded": True}), 200
    except Exception as e:
        return jsonify({"status": "unhealthy", "error": str(e)}), 500


if __name__ == '__main__':
    get_model()
    app.run(host='0.0.0.0', port=5000, debug=False)

"""Streamlit Web Application for interactive MNIST digit classification.

This module provides a beautiful, premium web UI for uploading handwritten
digit images and viewing model classification results with confidence bar charts.
"""

import os
import logging
from typing import Any
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Resolve model path relative to the script location
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "models", "mnist_model.h5"))
TARGET_SIZE = (28, 28)
PIXEL_MAX = 255.0
BACKGROUND_THRESHOLD = 127.0


@st.cache_resource
def load_cached_model() -> Any:
    """Loads the trained CNN model and caches it to prevent reloading.

    Returns:
        Any: The loaded Keras model.
    """
    logger.info("Loading Keras model for Streamlit (cached)...")
    return load_model(MODEL_PATH)


def preprocess_streamlit_image(img: Image.Image) -> np.ndarray:
    """Preprocesses an uploaded image to match the MNIST model's expected shape and scale.

    Args:
        img (Image.Image): Raw PIL image uploaded by the user.

    Returns:
        np.ndarray: Preprocessed image tensor of shape (1, 28, 28, 1).

    Explanation (Professor Mode):
    ┌─────────────────────────────┐
    │ 📌 WHAT IT DOES             │ Converts to grayscale, resizes, handles light/dark backgrounds, and normalizes pixels.
    │ ❓ WHY IT'S NEEDED          │ Ensures any arbitrary user image is mapped to the same domain as the training set.
    │ 📥 INPUT                    │ img: Image.Image
    │ 📤 OUTPUT                   │ np.ndarray of shape (1, 28, 28, 1) and dtype float32
    │ ⏱ TIME COMPLEXITY           │ O(H * W) where H, W are image dimensions.
    │ 🔢 MATHEMATICAL INTUITION   │ X_norm = (X_gray_resized / 255.0), inverting if the mean value is > 127.
    │ 🌍 REAL-WORLD ANALOGY       │ Cleaning and filtering a water sample before analyzing it in a lab.
    └─────────────────────────────┘
    """
    # Convert to grayscale
    img_gray = img.convert('L')
    
    # Resize to 28x28
    img_resized = img_gray.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
    
    # Check if background is white (average pixel value is high)
    img_array = np.array(img_resized)
    mean_pixel = np.mean(img_array)
    if mean_pixel > BACKGROUND_THRESHOLD:
        img_processed = ImageOps.invert(img_resized)
        img_array = np.array(img_processed)
    else:
        img_processed = img_resized
        
    # Normalize and reshape
    img_normalized = img_array.astype(np.float32) / PIXEL_MAX
    img_tensor = np.expand_dims(img_normalized, axis=(0, -1))
    return img_tensor


def main() -> None:
    """Main function to render the Streamlit Web Application."""
    st.set_page_config(
        page_title="MNIST Digit Classifier",
        page_icon="🧠",
        layout="centered",
        initial_sidebar_state="collapsed"
    )
    
    # Custom CSS
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Outfit', sans-serif;
        }
        
        .main-title {
            font-size: 3rem;
            font-weight: 800;
            background: linear-gradient(90deg, #2E5BFF, #FF3E96);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-align: center;
            margin-bottom: 0.5rem;
        }
        
        .sub-title {
            font-size: 1.2rem;
            color: #6c757d;
            text-align: center;
            margin-bottom: 2rem;
        }
        
        .prediction-card {
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(10px);
            border-radius: 15px;
            padding: 1.5rem;
            border: 1px solid rgba(255, 255, 255, 0.1);
            text-align: center;
            margin-top: 1rem;
        }
        
        .digit-display {
            font-size: 5rem;
            font-weight: 800;
            color: #2E5BFF;
            line-height: 1;
            margin: 1rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True
    )
    
    st.markdown("<h1 class='main-title'>MNIST Digit Classifier</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-title'>Interactive Deep Learning Classification Portal</p>", unsafe_allow_html=True)
    
    # Verify if model exists
    if not os.path.exists(MODEL_PATH):
        st.error(f"⚠️ Model file not found at `{MODEL_PATH}`. Please train the model first by running `python main.py --mode train`.")
        return
        
    # Load model
    try:
        model = load_cached_model()
    except Exception as e:
        st.error(f"Failed to load the model: {e}")
        return
        
    # File Uploader
    uploaded_file = st.file_uploader(
        "Upload a handwritten digit image (PNG, JPG, JPEG)...",
        type=["png", "jpg", "jpeg"]
    )
    
    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("### Uploaded Image")
            image = Image.open(uploaded_file)
            st.image(image, use_container_width=True, caption="Raw Uploaded Image")
            
        with col2:
            st.write("### Classification Results")
            
            with st.spinner("Classifying image..."):
                img_tensor = preprocess_streamlit_image(image)
                prediction_probs = model.predict(img_tensor, verbose=0)[0]
                
                predicted_digit = int(np.argmax(prediction_probs))
                confidence = float(prediction_probs[predicted_digit])
                
                st.markdown(
                    f"""
                    <div class='prediction-card'>
                        <h4>Predicted Digit</h4>
                        <div class='digit-display'>{predicted_digit}</div>
                        <p>Confidence: <b>{confidence*100:.2f}%</b></p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                
        # Confidence Chart
        st.write("### Class Probability Distribution")
        chart_data = pd.DataFrame({
            'Digit': [str(i) for i in range(10)],
            'Probability': prediction_probs
        })
        
        st.bar_chart(chart_data.set_index('Digit'))
        
        with st.expander("Show detailed probabilities"):
            st.dataframe(chart_data.style.format({'Probability': '{:.6f}'}))
            
    else:
        st.info("💡 Please upload an image of a handwritten digit to get started. Make sure the digit is centered and occupies most of the frame.")


if __name__ == "__main__":
    main()

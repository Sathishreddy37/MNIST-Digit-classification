"""Module for evaluating the trained CNN model and generating visualizations.

This module computes performance metrics (accuracy, confusion matrix, F1-scores)
and generates publication-quality plots saved directly to the outputs directory.
"""

import os
import logging
from typing import Dict, Any, List, Tuple
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import Sequential

# Setup logger
logger = logging.getLogger(__name__)

# Constants
OUTPUT_DIR = "outputs"
NUM_CLASSES = 10
GRID_SIZE = 5
SAMPLE_INFERENCE_COUNT = 25


def evaluate_model(
    model: Sequential,
    x_test: np.ndarray,
    y_test: np.ndarray
) -> Tuple[float, float, np.ndarray, Dict[str, Any], List[Tuple[int, int, int]]]:
    """Evaluates the model on the test set and calculates detailed metrics.

    Args:
        model (Sequential): The trained Keras model.
        x_test (np.ndarray): Preprocessed test features.
        y_test (np.ndarray): Preprocessed test labels (one-hot encoded).

    Returns:
        Tuple containing:
            - test_loss (float)
            - test_accuracy (float)
            - cm (np.ndarray): Confusion matrix.
            - report_dict (Dict[str, Any]): Classification report as a dictionary.
            - top_confused (List[Tuple[int, int, int]]): Top-3 most confused digit pairs.

    Explanation (Professor Mode):
    ┌─────────────────────────────┐
    │ 📌 WHAT IT DOES             │ Evaluates model on test data, computes confusion matrix, per-class F1-scores, and top-3 confused pairs.
    │ ❓ WHY IT'S NEEDED          │ Provides a rigorous, multi-dimensional assessment of generalization performance beyond simple accuracy.
    │ 📥 INPUT                    │ model: Sequential, x_test: np.ndarray, y_test: np.ndarray
    │ 📤 OUTPUT                   │ Tuple[float, float, np.ndarray, Dict[str, Any], List[Tuple[int, int, int]]]
    │ ⏱ TIME COMPLEXITY           │ O(N * P) where N is test sample count, P is model forward-pass complexity.
    │ 🔢 MATHEMATICAL INTUITION   │ Evaluates L_test and computes metrics based on Argmax(y_pred) vs Argmax(y_true).
    │ 🌍 REAL-WORLD ANALOGY       │ Grading a final exam and analyzing which questions the entire class got wrong.
    └─────────────────────────────┘
    """
    logger.info("Evaluating model on test set...")
    
    # Calculate loss and accuracy
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    logger.info(f"Test Loss: {loss:.4f}, Test Accuracy: {accuracy:.4f}")
    
    # Get predictions
    y_pred_probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)
    
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Compute classification report
    report_dict = classification_report(
        y_true, y_pred, target_names=[str(i) for i in range(NUM_CLASSES)], output_dict=True
    )
    
    # Identify top-3 most confused digit pairs
    confused_pairs = []
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if i != j:
                count = cm[i, j]
                confused_pairs.append((i, j, count))
    
    # Sort by count descending
    confused_pairs.sort(key=lambda x: x[2], reverse=True)
    top_confused = confused_pairs[:3]
    
    logger.info("Evaluation complete.")
    for idx, (true_val, pred_val, count) in enumerate(top_confused):
        logger.info(f"Top-{idx+1} Confusion: Digit {true_val} misclassified as {pred_val} ({count} times)")
        
    return loss, accuracy, cm, report_dict, top_confused


def generate_visualization_suite(
    history: Any,
    model: Sequential,
    x_test: np.ndarray,
    y_test: np.ndarray,
    cm: np.ndarray,
    report_dict: Dict[str, Any]
) -> None:
    """Generates and saves the 5 publication-quality evaluation plots.

    Args:
        history (Any): Keras training History object.
        model (Sequential): Trained Keras model.
        x_test (np.ndarray): Preprocessed test features.
        y_test (np.ndarray): Preprocessed test labels.
        cm (np.ndarray): Confusion matrix.
        report_dict (Dict[str, Any]): Classification report dictionary.

    Explanation (Professor Mode):
    ┌─────────────────────────────┐
    │ 📌 WHAT IT DOES             │ Plots and saves accuracy curves, loss curves, confusion heatmaps, sample grids, and F1 bar charts.
    │ ❓ WHY IT'S NEEDED          │ To visually diagnose model behavior, locate patterns of error, and document training dynamics.
    │ 📥 INPUT                    │ history: History, model: Sequential, x_test: np.ndarray, y_test: np.ndarray, cm: np.ndarray, report_dict: dict
    │ 📤 OUTPUT                   │ None (Saves files to outputs/ directory)
    │ ⏱ TIME COMPLEXITY           │ O(N) where N is the number of plots/samples visualized.
    │ 🔢 MATHEMATICAL INTUITION   │ Renders quantitative data (history logs, matrices) into 2D geometric representations.
    │ 🌍 REAL-WORLD ANALOGY       │ Creating slides for a research presentation to show your findings to a board of directors.
    └─────────────────────────────┘
    """
    logger.info(f"Generating visualization suite in '{OUTPUT_DIR}/'...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Set plotting style
    sns.set_theme(style="whitegrid")
    
    # 1. Training & Validation Accuracy Curve
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2, color='#1f77b4')
    if 'val_accuracy' in history.history:
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2, color='#ff7f0e')
        # Annotate peak validation accuracy
        val_acc = history.history['val_accuracy']
        best_epoch = np.argmax(val_acc)
        best_acc = val_acc[best_epoch]
        plt.scatter(best_epoch, best_acc, color='red', zorder=5)
        plt.annotate(
            f'Peak: {best_acc:.4f} (Ep {best_epoch+1})',
            xy=(best_epoch, best_acc),
            xytext=(best_epoch - 2, best_acc - 0.02),
            arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6)
        )
    plt.title('Training and Validation Accuracy Curves', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.legend(fontsize=11, loc='lower right')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'accuracy_curve.png'), dpi=300)
    plt.close()
    
    # 2. Training & Validation Loss Curve
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['loss'], label='Training Loss', linewidth=2, color='#2ca02c')
    if 'val_loss' in history.history:
        plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2, color='#d62728')
        # Annotate minimum validation loss
        val_loss = history.history['val_loss']
        best_epoch = np.argmin(val_loss)
        min_loss = val_loss[best_epoch]
        plt.scatter(best_epoch, min_loss, color='blue', zorder=5)
        plt.annotate(
            f'Min: {min_loss:.4f} (Ep {best_epoch+1})',
            xy=(best_epoch, min_loss),
            xytext=(best_epoch - 2, min_loss + 0.1),
            arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6)
        )
    plt.title('Training and Validation Loss Curves', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss (Categorical Crossentropy)', fontsize=12)
    plt.legend(fontsize=11, loc='upper right')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'loss_curve.png'), dpi=300)
    plt.close()
    
    # 3. Confusion Matrix Heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=[str(i) for i in range(NUM_CLASSES)],
        yticklabels=[str(i) for i in range(NUM_CLASSES)],
        cbar=True,
        square=True
    )
    plt.title('Confusion Matrix Heatmap', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Class', fontsize=12)
    plt.ylabel('Actual Class', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'), dpi=300)
    plt.close()
    
    # 4. Grid of 25 Test Predictions
    y_pred_probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)
    
    fig, axes = plt.subplots(GRID_SIZE, GRID_SIZE, figsize=(12, 12))
    # Select 25 random samples
    np.random.seed(42)
    indices = np.random.choice(len(x_test), SAMPLE_INFERENCE_COUNT, replace=False)
    
    for i, idx in enumerate(indices):
        ax = axes[i // GRID_SIZE, i % GRID_SIZE]
        img = x_test[idx].reshape(28, 28)
        true_label = y_true[idx]
        pred_label = y_pred[idx]
        confidence = y_pred_probs[idx][pred_label] * 100
        
        ax.imshow(img, cmap='gray')
        ax.axis('off')
        
        title_color = 'green' if true_label == pred_label else 'red'
        ax.set_title(
            f"T: {true_label} | P: {pred_label}\n({confidence:.1f}%)",
            color=title_color,
            fontsize=10,
            fontweight='bold'
        )
    plt.suptitle('Sample Predictions on Test Set', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'test_predictions_grid.png'), dpi=300)
    plt.close()
    
    # 5. Bar Chart: Per-Class F1 Score
    f1_scores = [report_dict[str(i)]['f1-score'] for i in range(NUM_CLASSES)]
    plt.figure(figsize=(10, 6))
    colors = sns.color_palette("viridis", n_colors=NUM_CLASSES)
    bars = plt.bar(range(NUM_CLASSES), f1_scores, color=colors, edgecolor='black')
    
    # Annotate heights
    for bar in bars:
        height = bar.get_height()
        plt.annotate(
            f'{height:.3f}',
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha='center',
            va='bottom',
            fontsize=9,
            fontweight='bold'
        )
        
    plt.title('Per-Class F1-Scores', fontsize=14, fontweight='bold')
    plt.xlabel('Digits', fontsize=12)
    plt.ylabel('F1-Score', fontsize=12)
    plt.xticks(range(NUM_CLASSES), [str(i) for i in range(NUM_CLASSES)], fontsize=11)
    plt.ylim(0.95, 1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'f1_scores_bar_chart.png'), dpi=300)
    plt.close()
    
    logger.info("Successfully saved all 5 visualization plots to the outputs/ directory.")

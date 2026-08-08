"""
Evaluation script for the facial emotion recognition models.
Evaluates all models in emotion_models/ directory and generates detailed reports.
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

# Add src to path for imports
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, PROJECT_ROOT.as_posix())

from src.config import (
    CLASS_NAMES,
    IMAGE_SIZE,
    BATCH_SIZE,
    SEED,
)
from src.preprocessing import _build_directory_dataset, _prepare_dataset

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Paths
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
PLOTS_DIR = REPORTS_DIR / "plots"
TEST_DATA_DIR = PROJECT_ROOT / "Data" / "test"
EVALUATION_REPORT_PATH = REPORTS_DIR / "evaluation_report.txt"
EVALUATION_JSON_PATH = REPORTS_DIR / "evaluation_results.json"

# Ensure directories exist
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def setup_gpu() -> None:
    """Configure GPU settings."""
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logger.info(f"✅ GPU Memory Growth enabled ({len(gpus)} GPU(s) detected)")
        except RuntimeError as e:
            logger.warning(f"⚠️  GPU setup warning: {e}")
    else:
        logger.info("⚠️  No GPU detected, using CPU")


def load_test_dataset() -> tf.data.Dataset:
    """Load and prepare the test dataset.
    
    Returns:
        Prepared test dataset.
    """
    logger.info(f"📂 Loading test dataset from {TEST_DATA_DIR}...")
    
    test_ds = _build_directory_dataset(TEST_DATA_DIR, shuffle=False)
    test_ds = _prepare_dataset(test_ds, training=False, augmentation=None)
    
    logger.info("✅ Test dataset loaded and prepared")
    return test_ds


def load_model(model_path: Path) -> Tuple[tf.keras.Model, str]:
    """Load a model from file.
    
    Args:
        model_path: Path to the model file.
        
    Returns:
        Loaded model and format type.
    """
    try:
        model = tf.keras.models.load_model(model_path.as_posix())
        format_type = "keras" if model_path.suffix == ".keras" else "h5"
        logger.info(f"✅ Loaded {model_path.name} ({format_type})")
        return model, format_type
    except Exception as e:
        logger.error(f"❌ Failed to load {model_path.name}: {e}")
        return None, None


def collect_predictions(model: tf.keras.Model, test_ds: tf.data.Dataset) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate predictions on test dataset.
    
    Args:
        model: Trained Keras model.
        test_ds: Test dataset.
        
    Returns:
        Tuple of (true_labels, predicted_labels, probabilities).
    """
    logger.info("🔮 Generating predictions...")
    
    probabilities = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)
    
    true_batches = []
    for _images, labels in test_ds:
        true_batches.append(np.argmax(labels.numpy(), axis=1))
    y_true = np.concatenate(true_batches, axis=0)
    
    return y_true, y_pred, probabilities


def evaluate_model(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    model_name: str,
) -> Dict:
    """Evaluate a single model.
    
    Args:
        model: Trained Keras model.
        test_ds: Test dataset.
        model_name: Name of the model.
        
    Returns:
        Dictionary with evaluation metrics.
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"📊 EVALUATING: {model_name}")
    logger.info(f"{'='*60}")
    
    # Get predictions
    y_true, y_pred, probabilities = collect_predictions(model, test_ds)
    
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    
    # Per-class metrics
    cm = confusion_matrix(y_true, y_pred)
    per_class_metrics = {}
    
    for idx, class_name in enumerate(CLASS_NAMES):
        tp = cm[idx, idx]
        fp = cm[:, idx].sum() - tp
        fn = cm[idx, :].sum() - tp
        
        class_accuracy = tp / (tp + fn) if (tp + fn) > 0 else 0
        class_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        class_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        class_f1 = 2 * (class_precision * class_recall) / (class_precision + class_recall) if (class_precision + class_recall) > 0 else 0
        
        per_class_metrics[class_name] = {
            "accuracy": float(class_accuracy),
            "precision": float(class_precision),
            "recall": float(class_recall),
            "f1": float(class_f1),
            "samples": int(cm[idx, :].sum()),
        }
    
    # Display results
    logger.info(f"✅ Evaluation complete!")
    logger.info(f"📈 Overall Metrics:")
    logger.info(f"   Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    logger.info(f"   Precision: {precision:.4f}")
    logger.info(f"   Recall:    {recall:.4f}")
    logger.info(f"   F1-Score:  {f1:.4f}")
    
    return {
        "model_name": model_name,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "y_true": y_true.tolist(),
        "y_pred": y_pred.tolist(),
        "confusion_matrix": cm.tolist(),
        "per_class_metrics": per_class_metrics,
        "total_samples": len(y_true),
    }


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> Path:
    """Plot and save confusion matrix.
    
    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        model_name: Name of the model (for file naming).
        
    Returns:
        Path to saved plot.
    """
    cm = confusion_matrix(y_true, y_pred, normalize="true") * 100.0
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        cbar_kws={"label": "Percentage (%)"},
    )
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    plt.title(f"Confusion Matrix - {model_name}", fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    # Save
    safe_name = model_name.replace("/", "_").replace("\\", "_")
    file_path = PLOTS_DIR / f"confusion_matrix_{safe_name}.png"
    plt.savefig(file_path.as_posix(), dpi=300, bbox_inches="tight")
    plt.close()
    
    logger.info(f"📁 Saved confusion matrix to {file_path}")
    return file_path


def plot_per_class_accuracy(per_class_metrics: Dict, model_name: str) -> Path:
    """Plot and save per-class accuracy metrics.
    
    Args:
        per_class_metrics: Dictionary with per-class metrics.
        model_name: Name of the model.
        
    Returns:
        Path to saved plot.
    """
    class_names = list(per_class_metrics.keys())
    accuracies = [per_class_metrics[c]["accuracy"] * 100 for c in class_names]
    precisions = [per_class_metrics[c]["precision"] * 100 for c in class_names]
    recalls = [per_class_metrics[c]["recall"] * 100 for c in class_names]
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    x = np.arange(len(class_names))
    width = 0.25
    
    bars1 = ax.bar(x - width, accuracies, width, label="Accuracy", alpha=0.8)
    bars2 = ax.bar(x, precisions, width, label="Precision", alpha=0.8)
    bars3 = ax.bar(x + width, recalls, width, label="Recall", alpha=0.8)
    
    ax.set_xlabel("Emotion Class", fontsize=12)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title(f"Per-Class Metrics - {model_name}", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    
    # Add value labels on bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                f"{height:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    
    plt.tight_layout()
    
    safe_name = model_name.replace("/", "_").replace("\\", "_")
    file_path = PLOTS_DIR / f"per_class_accuracy_{safe_name}.png"
    plt.savefig(file_path.as_posix(), dpi=300, bbox_inches="tight")
    plt.close()
    
    logger.info(f"📁 Saved per-class metrics to {file_path}")
    return file_path


def generate_text_report(results: List[Dict]) -> None:
    """Generate a text evaluation report.
    
    Args:
        results: List of evaluation results for all models.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    with open(EVALUATION_REPORT_PATH, "w") as f:
        f.write("="*80 + "\n")
        f.write("FACIAL EMOTION RECOGNITION - MODEL EVALUATION REPORT\n")
        f.write("="*80 + "\n\n")
        f.write(f"Generated: {timestamp}\n")
        f.write(f"Test Data Directory: {TEST_DATA_DIR}\n")
        f.write(f"Test Samples: {results[0]['total_samples']}\n")
        f.write(f"Emotion Classes: {len(CLASS_NAMES)}\n\n")
        
        # Summary table
        f.write("-"*80 + "\n")
        f.write("MODEL PERFORMANCE SUMMARY\n")
        f.write("-"*80 + "\n\n")
        
        f.write(f"{'Model Name':<30} {'Accuracy':<15} {'Precision':<15} {'Recall':<15} {'F1-Score':<15}\n")
        f.write("-"*90 + "\n")
        
        for result in results:
            model_name = result["model_name"][:29]
            accuracy = result["accuracy"] * 100
            precision = result["precision"] * 100
            recall = result["recall"] * 100
            f1 = result["f1"] * 100
            
            f.write(f"{model_name:<30} {accuracy:<14.2f}% {precision:<14.2f}% {recall:<14.2f}% {f1:<14.2f}%\n")
        
        f.write("\n\n")
        
        # Detailed results for each model
        for result in results:
            f.write("="*80 + "\n")
            f.write(f"MODEL: {result['model_name']}\n")
            f.write("="*80 + "\n\n")
            
            f.write(f"Overall Metrics:\n")
            f.write(f"  Accuracy:  {result['accuracy']*100:.2f}%\n")
            f.write(f"  Precision: {result['precision']*100:.2f}%\n")
            f.write(f"  Recall:    {result['recall']*100:.2f}%\n")
            f.write(f"  F1-Score:  {result['f1']*100:.2f}%\n")
            f.write(f"  Test Samples: {result['total_samples']}\n\n")
            
            f.write("Per-Class Metrics:\n")
            f.write("-"*80 + "\n")
            f.write(f"{'Class':<15} {'Accuracy':<15} {'Precision':<15} {'Recall':<15} {'F1-Score':<15} {'Samples':<10}\n")
            f.write("-"*90 + "\n")
            
            for class_name, metrics in result["per_class_metrics"].items():
                f.write(
                    f"{class_name:<15} {metrics['accuracy']*100:<14.2f}% "
                    f"{metrics['precision']*100:<14.2f}% {metrics['recall']*100:<14.2f}% "
                    f"{metrics['f1']*100:<14.2f}% {metrics['samples']:<10}\n"
                )
            
            f.write("\n\n")
    
    logger.info(f"📄 Text report saved to {EVALUATION_REPORT_PATH}")


def generate_comparison_plot(results: List[Dict]) -> Path:
    """Generate a comparison plot for all models.
    
    Args:
        results: List of evaluation results.
        
    Returns:
        Path to saved plot.
    """
    model_names = [r["model_name"] for r in results]
    accuracies = [r["accuracy"] * 100 for r in results]
    precisions = [r["precision"] * 100 for r in results]
    recalls = [r["recall"] * 100 for r in results]
    f1_scores = [r["f1"] * 100 for r in results]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(model_names))
    width = 0.2
    
    ax.bar(x - 1.5*width, accuracies, width, label="Accuracy", alpha=0.8)
    ax.bar(x - 0.5*width, precisions, width, label="Precision", alpha=0.8)
    ax.bar(x + 0.5*width, recalls, width, label="Recall", alpha=0.8)
    ax.bar(x + 1.5*width, f1_scores, width, label="F1-Score", alpha=0.8)
    
    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=45, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim([0, 105])
    
    plt.tight_layout()
    
    file_path = PLOTS_DIR / "model_comparison.png"
    plt.savefig(file_path.as_posix(), dpi=300, bbox_inches="tight")
    plt.close()
    
    logger.info(f"📁 Saved comparison plot to {file_path}")
    return file_path


def find_best_model(results: List[Dict]) -> Dict:
    """Find the model with highest accuracy.
    
    Args:
        results: List of evaluation results.
        
    Returns:
        Best performing result.
    """
    return max(results, key=lambda x: x["accuracy"])


def main() -> None:
    """Main evaluation pipeline."""
    logger.info("\n" + "="*80)
    logger.info("🚀 FACIAL EMOTION RECOGNITION - MODEL EVALUATION")
    logger.info("="*80 + "\n")
    
    # Setup
    setup_gpu()
    
    # Load test dataset
    test_ds = load_test_dataset()
    
    # Find all models
    model_files = sorted(MODELS_DIR.glob("*.h5")) + sorted(MODELS_DIR.glob("*.keras"))
    
    if not model_files:
        logger.error(f"❌ No models found in {MODELS_DIR}")
        return
    
    logger.info(f"📦 Found {len(model_files)} model(s) to evaluate")
    
    # Evaluate each model
    results = []
    for model_path in model_files:
        model, format_type = load_model(model_path)
        if model is None:
            continue
        
        try:
            result = evaluate_model(model, test_ds, model_path.stem)
            results.append(result)
            
            # Generate plots for this model
            y_true = np.array(result["y_true"])
            y_pred = np.array(result["y_pred"])
            
            plot_confusion_matrix(y_true, y_pred, result["model_name"])
            plot_per_class_accuracy(result["per_class_metrics"], result["model_name"])
            
        except Exception as e:
            logger.error(f"❌ Error evaluating {model_path.name}: {e}")
            continue
        finally:
            # Free memory
            del model
            tf.keras.backend.clear_session()
    
    if not results:
        logger.error("❌ No models were successfully evaluated")
        return
    
    # Generate reports
    generate_text_report(results)
    generate_comparison_plot(results)
    
    # Save JSON results
    with open(EVALUATION_JSON_PATH, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"📊 JSON results saved to {EVALUATION_JSON_PATH}")
    
    # Find and display best model
    best = find_best_model(results)
    logger.info("\n" + "="*80)
    logger.info("🏆 BEST PERFORMING MODEL")
    logger.info("="*80)
    logger.info(f"Model: {best['model_name']}")
    logger.info(f"Accuracy: {best['accuracy']*100:.2f}%")
    logger.info(f"Precision: {best['precision']*100:.2f}%")
    logger.info(f"Recall: {best['recall']*100:.2f}%")
    logger.info(f"F1-Score: {best['f1']*100:.2f}%")
    
    logger.info("\n" + "="*80)
    logger.info("✅ EVALUATION COMPLETE")
    logger.info("="*80)
    logger.info(f"📄 Reports saved to: {REPORTS_DIR}\n")


if __name__ == "__main__":
    main()

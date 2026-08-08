"""
Google Colab Evaluation Script for Facial Emotion Recognition
Run this in Google Colab to evaluate the model without stressing your MacBook battery.

Instructions:
1. Upload your trained model and data to Colab
2. Run this evaluation pipeline
3. Download the evaluation report and plots
"""

import os
import sys
from pathlib import Path

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Install required packages
os.system('pip install tensorflow opencv-python pandas numpy matplotlib scikit-learn plotly seaborn -q')

# Set up project paths
PROJECT_ROOT = Path('/content/drive/My Drive/emotion_recognition')  # Adjust as needed
DATA_DIR = PROJECT_ROOT / 'data' / 'raw'
MODEL_DIR = PROJECT_ROOT / 'models'
REPORTS_DIR = PROJECT_ROOT / 'reports'
PLOTS_DIR = REPORTS_DIR / 'plots'

# Ensure directories exist
for directory in [MODEL_DIR, REPORTS_DIR, PLOTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Add project to path
sys.path.insert(0, PROJECT_ROOT.as_posix())

import tensorflow as tf
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from src.config import CLASS_NAMES, IMAGE_SIZE, FINAL_MODEL_H5_PATH, TEST_DIR
from src.preprocessing import prepare_test_dataset

print("✅ Dependencies loaded successfully!")
print(f"📁 Project Root: {PROJECT_ROOT}")
print(f"🔋 GPU Available: {len(tf.config.list_physical_devices('GPU')) > 0}")
print(f"📊 Test Data: {TEST_DIR}")

# Configure GPU
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ GPU Memory Growth enabled")
    except RuntimeError as e:
        print(f"⚠️  GPU setup warning: {e}")

print("\n" + "="*60)
print("📊 STARTING EVALUATION ON GOOGLE COLAB")
print("="*60 + "\n")

try:
    # Load model
    print(f"📦 Loading model from {FINAL_MODEL_H5_PATH}...")
    model = tf.keras.models.load_model(FINAL_MODEL_H5_PATH.as_posix())
    print("✅ Model loaded successfully!\n")

    # Prepare test dataset
    print(f"📂 Preparing test dataset from {TEST_DIR}...")
    test_ds, _ = prepare_test_dataset()
    print(f"✅ Test dataset prepared\n")

    # Evaluate
    print("🔍 Evaluating model on test set...")
    test_loss, test_accuracy, test_top2_acc = model.evaluate(test_ds, verbose=0)
    print(f"\n📈 Test Results:")
    print(f"   Loss: {test_loss:.4f}")
    print(f"   Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print(f"   Top-2 Accuracy: {test_top2_acc:.4f} ({test_top2_acc*100:.2f}%)")

    # Generate detailed predictions for confusion matrix
    print("\n🔮 Generating predictions for detailed metrics...")
    all_preds = []
    all_true = []

    for images, labels in test_ds:
        predictions = model.predict(images, verbose=0)
        pred_classes = np.argmax(predictions, axis=1)
        true_classes = np.argmax(labels, axis=1)
        all_preds.extend(pred_classes)
        all_true.extend(true_classes)

    all_preds = np.array(all_preds)
    all_true = np.array(all_true)

    # Calculate detailed metrics
    print("\n📊 Detailed Classification Metrics:")
    precision = precision_score(all_true, all_preds, average='weighted', zero_division=0)
    recall = recall_score(all_true, all_preds, average='weighted', zero_division=0)
    weighted_f1 = f1_score(all_true, all_preds, average='weighted', zero_division=0)

    print(f"   Weighted Precision: {precision:.4f}")
    print(f"   Weighted Recall: {recall:.4f}")
    print(f"   Weighted F1-Score: {weighted_f1:.4f}")

    # Per-class metrics
    print("\n📋 Per-Class Metrics:")
    per_class_accuracy = []
    for i, class_name in enumerate(CLASS_NAMES):
        mask = all_true == i
        if mask.sum() > 0:
            acc = (all_preds[mask] == i).sum() / mask.sum()
            per_class_accuracy.append(acc)
            print(f"   {class_name}: {acc:.4f} ({acc*100:.2f}%)")
        else:
            per_class_accuracy.append(0)

    # Save evaluation report
    print("\n💾 Saving evaluation report...")
    report_path = REPORTS_DIR / "evaluation_report.txt"
    with open(report_path, 'w') as f:
        f.write("Facial Emotion Recognition - Evaluation Report\n")
        f.write("=" * 60 + "\n\n")
        f.write("Overall Accuracy: {:.4f} ({:.2f}%)\n".format(test_accuracy, test_accuracy*100))
        f.write("Overall Top-2 Accuracy: {:.4f} ({:.2f}%)\n".format(test_top2_acc, test_top2_acc*100))
        f.write("Test Loss: {:.4f}\n".format(test_loss))
        f.write("Weighted Precision: {:.4f}\n".format(precision))
        f.write("Weighted Recall: {:.4f}\n".format(recall))
        f.write("Weighted Average F1: {:.4f}\n".format(weighted_f1))
        f.write("\n" + "=" * 60 + "\n")
        f.write("Per-Class Accuracy:\n")
        f.write("=" * 60 + "\n")
        for class_name, acc in zip(CLASS_NAMES, per_class_accuracy):
            f.write(f"{class_name}: {acc:.4f} ({acc*100:.2f}%)\n")
        f.write("\n" + "=" * 60 + "\n")
        f.write("Classification Report:\n")
        f.write("=" * 60 + "\n")
        f.write(classification_report(all_true, all_preds, target_names=CLASS_NAMES))
    print(f"✅ Report saved to {report_path}\n")

    # Generate and save confusion matrix
    print("📊 Generating confusion matrix...")
    cm = confusion_matrix(all_true, all_preds)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title('Confusion Matrix - Facial Emotion Recognition')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    cm_path = PLOTS_DIR / 'confusion_matrix.png'
    plt.savefig(cm_path, dpi=150, bbox_inches='tight')
    print(f"✅ Confusion matrix saved to {cm_path}\n")
    plt.close()

    # Generate per-class accuracy plot
    print("📊 Generating per-class accuracy plot...")
    plt.figure(figsize=(12, 6))
    plt.bar(CLASS_NAMES, per_class_accuracy, color='steelblue', alpha=0.8)
    plt.title('Per-Class Accuracy - Facial Emotion Recognition')
    plt.ylabel('Accuracy')
    plt.xlabel('Emotion Class')
    plt.ylim([0, 1])
    for i, v in enumerate(per_class_accuracy):
        plt.text(i, v + 0.02, f'{v:.2%}', ha='center', va='bottom')
    plt.tight_layout()
    acc_path = PLOTS_DIR / 'per_class_accuracy.png'
    plt.savefig(acc_path, dpi=150, bbox_inches='tight')
    print(f"✅ Per-class accuracy plot saved to {acc_path}\n")
    plt.close()

    print("\n" + "="*60)
    print("✅ EVALUATION COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"\n📁 Results Location:")
    print(f"   Reports: {REPORTS_DIR}")
    print(f"   Plots: {PLOTS_DIR}")
    print(f"\n💡 Download these files from Colab before using on your MacBook")

except Exception as e:
    print(f"\n❌ Evaluation failed: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*60)
print("🎯 All heavy computation done on Colab!")
print("Your MacBook battery is saved! 🔋✨")
print("="*60)

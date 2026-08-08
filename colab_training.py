"""
Google Colab Training Script for Facial Emotion Recognition
Run this in Google Colab to train the model without stressing your MacBook battery.

Instructions:
1. Upload this file and your data to Colab
2. Install dependencies
3. Run the training pipeline
"""

import os
import sys
from pathlib import Path

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Install required packages
os.system('pip install tensorflow opencv-python pandas numpy matplotlib plotly -q')

# Set up project paths
PROJECT_ROOT = Path('/content/drive/My Drive/emotion_recognition')  # Adjust as needed
DATA_DIR = PROJECT_ROOT / 'data' / 'raw'
MODEL_DIR = PROJECT_ROOT / 'models'
REPORTS_DIR = PROJECT_ROOT / 'reports'
LOGS_DIR = PROJECT_ROOT / 'logs'

# Ensure directories exist
for directory in [MODEL_DIR, REPORTS_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Add project to path
sys.path.insert(0, PROJECT_ROOT.as_posix())

import tensorflow as tf
import pandas as pd
import numpy as np
from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    IMAGE_SIZE,
    LABEL_SMOOTHING,
    PHASE1_EPOCHS,
    PHASE1_LR,
    PHASE2_EPOCHS,
    PHASE2_LR,
    SEED,
)
from src.preprocessing import prepare_datasets
from src.model import build_model, unfreeze_top_layers, configure_logging as configure_model_logging
from src.train import train_model

print("✅ Dependencies loaded successfully!")
print(f"📁 Project Root: {PROJECT_ROOT}")
print(f"🔋 GPU Available: {len(tf.config.list_physical_devices('GPU')) > 0}")
print(f"💾 Data Directory: {DATA_DIR}")

# Configure GPU for optimal performance
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ GPU Memory Growth enabled for {len(gpus)} GPU(s)")
    except RuntimeError as e:
        print(f"⚠️  GPU setup warning: {e}")

# Start training
print("\n" + "="*60)
print("🚀 STARTING HEAVY TRAINING ON GOOGLE COLAB")
print("="*60 + "\n")

try:
    configure_model_logging()
    metrics = train_model()
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"\n📊 Final Metrics:")
    for key, value in metrics.items():
        print(f"   {key}: {value}")
    print(f"\n✨ Models saved to: {MODEL_DIR}")
    print(f"📈 Reports saved to: {REPORTS_DIR}")
except Exception as e:
    print(f"\n❌ Training failed: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*60)
print("💡 Next Steps:")
print("   1. Download models from /models/ folder")
print("   2. Download reports from /reports/ folder")
print("   3. Transfer back to your MacBook for local inference")
print("="*60)

<div align="center">

# 🧠 Real-Time Facial Emotion Recognition

**A production-ready deep learning system that classifies 8 human emotions from faces in real time.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12%2B-FF6F00?logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org)

<img src="https://img.shields.io/badge/Emotions-8%20Classes-blueviolet" />
<img src="https://img.shields.io/badge/Architecture-Hybrid%20CNN%20%2B%20MobileNetV2-orange" />
<img src="https://img.shields.io/badge/Training-Two--Stage%20Fine--tuning-teal" />

</div>

---

## 📌 What Is This?

This project is a complete, end-to-end facial emotion recognition system built from scratch. It combines a **custom CNN feature extractor** with **MobileNetV2 transfer learning** into a single hybrid model that classifies faces into eight emotions:

> **Anger · Contempt · Disgust · Fear · Happy · Neutral · Sad · Surprise**

The pipeline covers everything: dataset cleaning, augmented training, two-stage fine-tuning, evaluation with reports and plots, real-time webcam inference, and a polished Streamlit dashboard.

---

## ✨ Key Features

| Feature | Details |
|---|---|
| 🔀 Hybrid Architecture | Custom CNN front-end fused with MobileNetV2 backbone via concatenation |
| 🎓 Two-Stage Training | Phase 1 trains the head; Phase 2 unfreezes top-30 backbone layers for fine-tuning |
| 🧹 Data Cleaning | MD5 deduplication, corrupt image removal, RGB conversion, and manifest CSV |
| ⚖️ Class Balancing | Sklearn-computed class weights fed to `model.fit()` |
| 📊 Full Evaluation Suite | Confusion matrix, per-class accuracy, classification report, JSON + text outputs |
| 🎥 Live Webcam | Real-time inference with bounding boxes, confidence bars, and FPS counter |
| 🌐 Streamlit Dashboard | Upload tab, browser webcam tab, and demo tab with Plotly charts |
| ☁️ Colab Support | Dedicated scripts to train and evaluate on Google Colab free GPU |

---

## 🏗️ Architecture Overview

```
Input Image (75×75×3)
        │
        ├─────────────────────────────────────────────┐
        │                                             │
   [ Stage A — Custom CNN ]              [ Stage B — MobileNetV2 ]
   Conv(32) → BN → ReLU × 2             Frozen backbone (imagenet weights)
   MaxPool → Dropout(0.25)              GlobalAveragePooling2D
   Conv(64) → BN → ReLU × 2
   MaxPool → Dropout(0.25)
   Conv(128) → BN → ReLU
   MaxPool → Dropout(0.25)
   Flatten
        │                                             │
        └─────────────── Concatenate ─────────────────┘
                              │
                    Dense(512) → BN → Dropout(0.4)
                    Dense(256) → BN → Dropout(0.4)
                              │
                    Softmax(8 classes)
```

**Phase 1** — Train head layers with backbone frozen (LR = 1e-3, 30 epochs)  
**Phase 2** — Unfreeze top 30 MobileNetV2 layers, fine-tune everything (LR = 1e-4, 20 epochs)

---

## 📁 Project Structure

```
emotion_recognition/
│
├── src/                          # Core Python package
│   ├── __init__.py
│   ├── config.py                 # All paths, hyperparams, class names
│   ├── data_cleaning.py          # Dedup, validation, manifest generation
│   ├── preprocessing.py          # TF dataset pipeline + augmentation
│   ├── model.py                  # Hybrid model definition
│   ├── train.py                  # Two-phase training loop
│   ├── evaluate.py               # Test-set evaluation + plots
│   └── predict.py                # Image + webcam inference (EmotionPredictor)
│
├── app.py                        # Streamlit dashboard
├── evaluation.py                 # Standalone multi-model evaluator
├── colab_training.py             # Google Colab training script
├── colab_evaluation.py           # Google Colab evaluation script
│
├── Data/                         # Dataset (not committed)
│   ├── test/
│   └── raw/  →  train/ val/ test/
│
├── models/                       # Trained weights (not committed)
│   ├── best_phase1.h5
│   ├── best_phase2.h5
│   └── emotion_model_final.h5
│
├── reports/                      # Auto-generated evaluation outputs
│   ├── plots/
│   ├── evaluation_report.txt
│   ├── phase1_training_log.csv
│   └── phase2_training_log.csv
│
├── requirements.txt              # Full training + inference dependencies
├── requirements_local.txt        # Lightweight local inference only
└── README.md
```

---

## 🚀 Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/nikitasachan2004/face-emotion-recognition.git
cd face-emotion-recognition
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Prepare Your Dataset

Place your dataset inside:

```
emotion_recognition/data/raw/
├── train/
│   ├── Anger/
│   ├── Contempt/
│   ├── Disgust/
│   ├── Fear/
│   ├── Happy/
│   ├── Neutral/
│   ├── Sad/
│   └── Surprise/
├── val/   (same structure)
└── test/  (same structure)
```

> Recommended: [Balanced AffectNet](https://www.kaggle.com/datasets/) or any 8-class emotion dataset.

### 3. Run the Pipeline

```bash
# Step 1 — Clean and validate the dataset
python -m src.data_cleaning

# Step 2 — Verify the data pipeline
python -m src.preprocessing

# Step 3 — Train the model (two phases)
python -m src.train

# Step 4 — Evaluate on test set
python -m src.evaluate

# Step 5 — Run webcam inference
python src/predict.py

# Step 6 — Launch the Streamlit dashboard
streamlit run app.py
```

---

## ☁️ Training on Google Colab

If you don't want to stress your local machine, use the Colab scripts:

```bash
# Upload colab_training.py to Google Colab
# Mount your Google Drive and set PROJECT_ROOT
# Then run — it handles GPU setup automatically
```

After training, download `models/` and `reports/` back to your machine and run `app.py` locally.

---

## 📊 Streamlit Dashboard

```bash
streamlit run app.py
```

| Tab | What it does |
|---|---|
| **Upload Image** | Upload any face image — get predictions, confidence bar chart, and annotated output |
| **Webcam (Live)** | Browser-based live webcam inference via `streamlit-webrtc` |
| **Demo / Samples** | Pre-built demo for each emotion with model accuracy metrics |

The sidebar shows architecture info, total parameters, and best validation accuracy read live from training logs.

---

## 🎥 Standalone Webcam

```bash
python src/predict.py
```

- Live bounding boxes with per-emotion colour coding
- Confidence bars rendered beneath each face
- FPS counter in top-left
- Press **`q`** to quit, **`s`** to save a screenshot

---

## ⚙️ Configuration

Everything lives in `src/config.py`. Key knobs:

```python
IMAGE_SIZE      = (75, 75)      # Input resolution
BATCH_SIZE      = 128
NUM_CLASSES     = 8
PHASE1_EPOCHS   = 30            # Frozen backbone training
PHASE2_EPOCHS   = 20            # Fine-tuning
PHASE1_LR       = 1e-3
PHASE2_LR       = 1e-4
DROPOUT_RATE    = 0.4
LABEL_SMOOTHING = 0.15
SEED            = 42
```

---

## 📈 Expected Results

| Metric | Target |
|---|---|
| Validation Accuracy | > 85% |
| Weighted F1-Score | > 0.84 |
| Top-2 Accuracy | > 95% |

Training artifacts are saved automatically:

```
reports/phase1_training_log.csv
reports/phase2_training_log.csv
reports/evaluation_report.txt
reports/plots/accuracy_curve.png
reports/plots/loss_curve.png
reports/plots/confusion_matrix.png
reports/plots/per_class_accuracy.png
```

---

## 🛠️ Tech Stack

| Library | Purpose |
|---|---|
| TensorFlow / Keras | Model definition, training, inference |
| MobileNetV2 | Transfer learning backbone |
| OpenCV | Face detection (Haar cascade), webcam capture |
| Streamlit | Interactive web dashboard |
| Plotly | Interactive probability charts |
| scikit-learn | Class weights, metrics, confusion matrix |
| Pandas | Training logs, CSV I/O |
| Pillow | Image loading, RGB conversion |
| tqdm | Progress bars during data cleaning |
| seaborn | Confusion matrix heatmaps |

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

## 🙋 Author

**Nikita Sachan**  
Built with curiosity, caffeine, and a lot of model checkpoints ☕

---

<div align="center">
<sub>If this helped you, consider giving it a ⭐</sub>
</div>

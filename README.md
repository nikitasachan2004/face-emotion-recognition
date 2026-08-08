# Real-Time Facial Emotion Recognition

This project is a complete Python-based real-time facial emotion recognition system built with TensorFlow, OpenCV, and Streamlit. It uses a hybrid architecture that combines a custom CNN feature extractor with a MobileNetV2 transfer-learning branch to classify eight emotions: `Anger`, `Contempt`, `Disgust`, `Fear`, `Happy`, `Neutral`, `Sad`, and `Surprise`.

## Project Description

The system is organized as a production-style pipeline:

- Dataset cleaning and validation
- TensorFlow preprocessing with augmentation and class weighting
- Two-stage hybrid CNN + MobileNetV2 training
- Test-set evaluation with saved reports and plots
- Prediction utilities for static images and live webcam frames
- A polished Streamlit dashboard with upload, webcam, and demo tabs

## Dataset Setup Instructions

Place the Balanced AffectNet dataset inside the following folder:

```text
emotion_recognition/data/raw/
├── train/
├── val/
└── test/
```

Each split must contain the same eight subfolders:

```text
Anger/ Contempt/ Disgust/ Fear/ Happy/ Neutral/ Sad/ Surprise/
```

Expected example:

```text
emotion_recognition/data/raw/train/Happy/...
emotion_recognition/data/raw/val/Sad/...
emotion_recognition/data/raw/test/Surprise/...
```

If your dataset currently lives elsewhere, move or copy it into `emotion_recognition/data/raw/` before running the pipeline.

## Installation

Use Python 3.10+ and install dependencies with:

```bash
cd emotion_recognition
pip install -r requirements.txt
```

## How To Run Each Step

Run the commands from inside the `emotion_recognition/` project folder:

```bash
python -m src.data_cleaning
python -m src.preprocessing
python -m src.train
python -m src.evaluate
python src/predict.py
streamlit run app.py
```

Execution order:

1. `python -m src.data_cleaning`
2. `python -m src.preprocessing`
3. `python -m src.train`
4. `python -m src.evaluate`
5. `python src/predict.py`
6. `streamlit run app.py`

## Expected Accuracy Results

The training pipeline is designed to support strong validation accuracy on the Balanced AffectNet dataset by combining:

- Data validation and cleaning
- Lightweight augmentation
- Label smoothing
- Transfer learning with MobileNetV2
- Fine-tuning of top backbone layers

Target outcome:

- Greater than `85%` validation accuracy
- Strong weighted F1-score on the held-out test set

Actual metrics are saved after training to:

- `reports/phase1_training_log.csv`
- `reports/phase2_training_log.csv`
- `reports/evaluation_report.txt`
- `reports/plots/`

## Webcam Usage Instructions

Two webcam modes are supported:

### Standalone OpenCV Webcam

```bash
python src/predict.py
```

- Press `q` to quit
- Press `s` to save a screenshot
- The app overlays bounding boxes, emotion labels, confidence bars, and FPS

### Streamlit Browser Webcam

```bash
streamlit run app.py
```

- Open the `Webcam (Live)` tab
- Allow browser camera access
- If `streamlit-webrtc` is unavailable, the app will show instructions to use the standalone OpenCV webcam flow

## File Structure Explanation

```text
emotion_recognition/
├── data/
│   └── raw/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_cleaning.py
│   ├── preprocessing.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── models/
├── reports/
│   ├── plots/
│   └── evaluation_report.txt
├── app.py
├── requirements.txt
└── README.md
```

## What Each File Does

- `src/config.py`: Centralized constants, paths, and hyperparameters
- `src/data_cleaning.py`: Validates images, removes duplicates, and creates a manifest
- `src/preprocessing.py`: Builds TensorFlow datasets, normalization, augmentation, and class weights
- `src/model.py`: Defines the hybrid model and MobileNetV2 fine-tuning helper
- `src/train.py`: Runs the two-stage training workflow and exports artifacts
- `src/evaluate.py`: Evaluates the trained model and writes full reports
- `src/predict.py`: Supports image, frame, and webcam inference
- `app.py`: Streamlit dashboard for upload, live webcam, and demos

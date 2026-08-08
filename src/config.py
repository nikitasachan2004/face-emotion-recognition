"""Central configuration for the facial emotion recognition project."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"
MODEL_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
PLOTS_DIR = REPORTS_DIR / "plots"
LOGS_DIR = PROJECT_ROOT / "logs"
MANIFEST_PATH = REPORTS_DIR / "cleaned_manifest.csv"
EVALUATION_REPORT_PATH = REPORTS_DIR / "evaluation_report.txt"

IMAGE_SIZE = (75, 75)
BATCH_SIZE = 128
NUM_CLASSES = 8
CLASS_NAMES = [
    "Anger",
    "Contempt",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise",
]

PHASE1_EPOCHS = 30
PHASE2_EPOCHS = 20
PHASE1_LR = 1e-3
PHASE2_LR = 1e-4
DROPOUT_RATE = 0.4
LABEL_SMOOTHING = 0.15
SEED = 42

FACE_DETECTION_SCALE = 1.05
FACE_DETECTION_MIN_NEIGHBORS = 4
FACE_DETECTION_MIN_SIZE = (24, 24)

TRAINING_LOG_PHASE1 = REPORTS_DIR / "phase1_training_log.csv"
TRAINING_LOG_PHASE2 = REPORTS_DIR / "phase2_training_log.csv"
ACCURACY_PLOT_PATH = PLOTS_DIR / "accuracy_curve.png"
LOSS_PLOT_PATH = PLOTS_DIR / "loss_curve.png"
CONFUSION_MATRIX_PATH = PLOTS_DIR / "confusion_matrix.png"
PER_CLASS_ACCURACY_PATH = PLOTS_DIR / "per_class_accuracy.png"

PHASE1_MODEL_PATH = MODEL_DIR / "best_phase1.h5"
PHASE2_MODEL_PATH = MODEL_DIR / "best_phase2.h5"
FINAL_MODEL_H5_PATH = MODEL_DIR / "emotion_model_final.h5"
FINAL_SAVEDMODEL_DIR = MODEL_DIR / "emotion_model_savedmodel"

EMOTION_COLORS = {
    "Anger": (0, 0, 255),
    "Contempt": (203, 192, 255),
    "Disgust": (0, 165, 255),
    "Fear": (128, 0, 128),
    "Happy": (0, 255, 0),
    "Neutral": (128, 128, 128),
    "Sad": (255, 0, 0),
    "Surprise": (0, 255, 255),
}


def ensure_directories() -> None:
    """Create required project directories.

    Args:
        None.

    Returns:
        None.
    """

    for directory in [MODEL_DIR, REPORTS_DIR, PLOTS_DIR, LOGS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

"""Evaluation utilities for the facial emotion recognition model."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .config import (
    CLASS_NAMES,
    CONFUSION_MATRIX_PATH,
    EVALUATION_REPORT_PATH,
    FINAL_MODEL_H5_PATH,
    PER_CLASS_ACCURACY_PATH,
    SEED,
    ensure_directories,
)
from .preprocessing import configure_logging as configure_preprocessing_logging, prepare_datasets


LOGGER = logging.getLogger(__name__)


def configure_logging() -> None:
    """Configure module logging.

    Args:
        None.

    Returns:
        None.
    """

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def collect_predictions(model: tf.keras.Model, test_ds: tf.data.Dataset) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate predictions and labels for the test dataset.

    Args:
        model: Trained Keras model.
        test_ds: Test dataset.

    Returns:
        Tuple of true labels, predicted labels, and probabilities.
    """

    probabilities = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)

    true_batches = []
    for _images, labels in test_ds:
        true_batches.append(np.argmax(labels.numpy(), axis=1))
    y_true = np.concatenate(true_batches, axis=0)
    return y_true, y_pred, probabilities


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """Plot and save the normalized confusion matrix.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.

    Returns:
        None.
    """

    cm = confusion_matrix(y_true, y_pred, normalize="true") * 100.0
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Normalized Confusion Matrix")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=300)
    plt.close()
    LOGGER.info("Saved confusion matrix to %s", CONFUSION_MATRIX_PATH)


def plot_per_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Plot and save per-class accuracy.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.

    Returns:
        Mapping of class name to per-class accuracy.
    """

    accuracies: Dict[str, float] = {}
    for class_index, class_name in enumerate(CLASS_NAMES):
        mask = y_true == class_index
        accuracies[class_name] = float((y_pred[mask] == y_true[mask]).mean()) if mask.any() else 0.0

    plt.figure(figsize=(10, 6))
    plt.bar(accuracies.keys(), accuracies.values(), color="#00c2ff")
    plt.ylim(0.0, 1.0)
    plt.ylabel("Accuracy")
    plt.title("Per-Class Accuracy")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(PER_CLASS_ACCURACY_PATH, dpi=300)
    plt.close()
    LOGGER.info("Saved per-class accuracy chart to %s", PER_CLASS_ACCURACY_PATH)
    return accuracies


def write_evaluation_report(
    accuracy: float,
    top2_accuracy: float,
    weighted_f1: float,
    class_report: str,
    per_class_accuracy: Dict[str, float],
) -> None:
    """Persist a text evaluation report.

    Args:
        accuracy: Overall test accuracy.
        top2_accuracy: Top-2 accuracy.
        weighted_f1: Weighted average F1 score.
        class_report: Classification report text.
        per_class_accuracy: Per-class accuracy mapping.

    Returns:
        None.
    """

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "Emotion Recognition Evaluation Report",
        f"Timestamp: {timestamp}",
        "",
        f"Overall Accuracy: {accuracy:.4f}",
        f"Top-2 Accuracy: {top2_accuracy:.4f}",
        f"Weighted Average F1: {weighted_f1:.4f}",
        "",
        "Per-Class Accuracy:",
    ]
    lines.extend([f"- {label}: {score:.4f}" for label, score in per_class_accuracy.items()])
    lines.extend(["", "Classification Report:", class_report])
    EVALUATION_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Saved evaluation report to %s", EVALUATION_REPORT_PATH)


def evaluate_model() -> Dict[str, float]:
    """Evaluate the final model on the test set.

    Args:
        None.

    Returns:
        Summary metric dictionary.
    """

    ensure_directories()
    _train_ds, _val_ds, test_ds, _class_names, _class_weights = prepare_datasets()
    model = tf.keras.models.load_model(FINAL_MODEL_H5_PATH.as_posix())
    test_metrics = model.evaluate(test_ds, verbose=1)
    metric_names = dict(zip(model.metrics_names, test_metrics))

    y_true, y_pred, probabilities = collect_predictions(model, test_ds)
    accuracy = accuracy_score(y_true, y_pred)
    top2_accuracy = tf.keras.metrics.top_k_categorical_accuracy(
        tf.one_hot(y_true, depth=len(CLASS_NAMES)),
        probabilities,
        k=2,
    )
    top2_accuracy_value = float(tf.reduce_mean(top2_accuracy).numpy())
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")
    class_report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)

    LOGGER.info("Test Summary")
    LOGGER.info("%-20s %-10s", "Metric", "Value")
    LOGGER.info("%-20s %-10.4f", "accuracy", accuracy)
    LOGGER.info("%-20s %-10.4f", "top2_accuracy", top2_accuracy_value)
    LOGGER.info("%-20s %-10.4f", "weighted_f1", weighted_f1)
    LOGGER.info("Classification report:\n%s", class_report)

    plot_confusion_matrix(y_true, y_pred)
    per_class_accuracy = plot_per_class_accuracy(y_true, y_pred)
    write_evaluation_report(accuracy, top2_accuracy_value, weighted_f1, class_report, per_class_accuracy)

    metric_names["accuracy"] = accuracy
    metric_names["top2_accuracy"] = top2_accuracy_value
    metric_names["weighted_f1"] = weighted_f1
    return {key: float(value) for key, value in metric_names.items()}


def main() -> None:
    """Entry point for command-line evaluation.

    Args:
        None.

    Returns:
        None.
    """

    tf.keras.utils.set_random_seed(SEED)
    configure_logging()
    configure_preprocessing_logging()
    try:
        metrics = evaluate_model()
        LOGGER.info("Evaluation complete: %s", metrics)
    except Exception as exc:  # pylint: disable=broad-except
        LOGGER.exception("Evaluation failed: %s", exc)
        raise


if __name__ == "__main__":
    main()

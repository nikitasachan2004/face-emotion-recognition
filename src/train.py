"""Training pipeline for the hybrid facial emotion recognition model."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf

from .config import (
    ACCURACY_PLOT_PATH,
    FINAL_MODEL_H5_PATH,
    FINAL_SAVEDMODEL_DIR,
    LABEL_SMOOTHING,
    LOGS_DIR,
    LOSS_PLOT_PATH,
    PHASE1_EPOCHS,
    PHASE1_LR,
    PHASE1_MODEL_PATH,
    PHASE2_EPOCHS,
    PHASE2_LR,
    PHASE2_MODEL_PATH,
    SEED,
    TRAINING_LOG_PHASE1,
    TRAINING_LOG_PHASE2,
    ensure_directories,
)
from .model import build_model, configure_logging as configure_model_logging, unfreeze_top_layers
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


def build_phase1_callbacks() -> List[tf.keras.callbacks.Callback]:
    """Create callbacks for phase 1 training.

    Args:
        None.

    Returns:
        List of Keras callbacks.
    """

    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=PHASE1_MODEL_PATH.as_posix(),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.TensorBoard(log_dir=(LOGS_DIR / "phase1").as_posix()),
        tf.keras.callbacks.CSVLogger(TRAINING_LOG_PHASE1.as_posix()),
    ]


def get_resume_epoch(log_path: Path) -> int:
    """Determine the next epoch number from a CSV training log.

    Args:
        log_path: Path to the CSV log file.

    Returns:
        Next epoch index to train from.
    """

    if not log_path.exists():
        return 0

    training_df = pd.read_csv(log_path)
    if training_df.empty:
        return 0
    return int(training_df["epoch"].max()) + 1


def build_phase2_callbacks() -> List[tf.keras.callbacks.Callback]:
    """Create callbacks for phase 2 fine-tuning.

    Args:
        None.

    Returns:
        List of Keras callbacks.
    """

    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=PHASE2_MODEL_PATH.as_posix(),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(TRAINING_LOG_PHASE2.as_posix()),
    ]


def compile_for_finetuning(model: tf.keras.Model) -> tf.keras.Model:
    """Recompile the model for fine-tuning.

    Args:
        model: Model to recompile.

    Returns:
        Recompiled model.
    """

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE2_LR),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=2, name="top2_acc")],
    )
    return model


def merge_histories(history_phase1: tf.keras.callbacks.History, history_phase2: tf.keras.callbacks.History) -> pd.DataFrame:
    """Merge training histories into a single DataFrame.

    Args:
        history_phase1: History from phase 1.
        history_phase2: History from phase 2.

    Returns:
        Combined pandas DataFrame.
    """

    phase1_df = pd.DataFrame(history_phase1.history)
    phase1_df["phase"] = "phase1"
    phase1_df["epoch"] = range(1, len(phase1_df) + 1)

    phase2_df = pd.DataFrame(history_phase2.history)
    phase2_df["phase"] = "phase2"
    phase2_df["epoch"] = range(len(phase1_df) + 1, len(phase1_df) + len(phase2_df) + 1)
    return pd.concat([phase1_df, phase2_df], ignore_index=True)


def plot_training_curves(history_df: pd.DataFrame) -> None:
    """Plot accuracy and loss curves.

    Args:
        history_df: Combined training history DataFrame.

    Returns:
        None.
    """

    plt.figure(figsize=(10, 6))
    plt.plot(history_df["epoch"], history_df["accuracy"], label="Train Accuracy", linewidth=2)
    plt.plot(history_df["epoch"], history_df["val_accuracy"], label="Val Accuracy", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(ACCURACY_PLOT_PATH, dpi=300)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(history_df["epoch"], history_df["loss"], label="Train Loss", linewidth=2)
    plt.plot(history_df["epoch"], history_df["val_loss"], label="Val Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(LOSS_PLOT_PATH, dpi=300)
    plt.close()

    LOGGER.info("Saved training curves to %s and %s", ACCURACY_PLOT_PATH, LOSS_PLOT_PATH)


def save_final_model(model: tf.keras.Model) -> None:
    """Persist the final model in H5 and SavedModel formats.

    Args:
        model: Model to save.

    Returns:
        None.
    """

    model.save(FINAL_MODEL_H5_PATH.as_posix())
    if FINAL_SAVEDMODEL_DIR.exists():
        shutil.rmtree(FINAL_SAVEDMODEL_DIR)
    model.export(FINAL_SAVEDMODEL_DIR.as_posix())
    LOGGER.info("Saved final model to %s and %s", FINAL_MODEL_H5_PATH, FINAL_SAVEDMODEL_DIR)


def train_model() -> Dict[str, float]:
    """Train the model in two phases and save outputs.

    Args:
        None.

    Returns:
        Dictionary with key training metrics.
    """

    ensure_directories()
    train_ds, val_ds, _test_ds, _class_names, class_weights = prepare_datasets()

    resume_phase1 = os.getenv("RESUME_PHASE1", "0") == "1"
    initial_epoch = 0
    model = build_model()

    if resume_phase1 and PHASE1_MODEL_PATH.exists():
        initial_epoch = get_resume_epoch(TRAINING_LOG_PHASE1)
        model.load_weights(PHASE1_MODEL_PATH.as_posix())
        LOGGER.info(
            "Resuming phase 1 training from checkpoint %s at epoch %d",
            PHASE1_MODEL_PATH,
            initial_epoch,
        )

    history_phase1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=PHASE1_EPOCHS,
        initial_epoch=initial_epoch,
        class_weight=class_weights,
        callbacks=build_phase1_callbacks(),
        verbose=1,
    )

    model.load_weights(PHASE1_MODEL_PATH.as_posix())
    model = unfreeze_top_layers(model, num_layers=30)
    model = compile_for_finetuning(model)

    history_phase2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=PHASE2_EPOCHS,
        class_weight=class_weights,
        callbacks=build_phase2_callbacks(),
        verbose=1,
    )

    model.load_weights(PHASE2_MODEL_PATH.as_posix())
    save_final_model(model)

    history_df = merge_histories(history_phase1, history_phase2)
    plot_training_curves(history_df)

    best_val_accuracy = max(history_df["val_accuracy"].max(), 0.0)
    LOGGER.info("Final best validation accuracy: %.4f", best_val_accuracy)
    return {"best_val_accuracy": float(best_val_accuracy)}


def main() -> None:
    """Command-line entry point for model training.

    Args:
        None.

    Returns:
        None.
    """

    tf.keras.utils.set_random_seed(SEED)
    configure_logging()
    configure_model_logging()
    configure_preprocessing_logging()
    try:
        metrics = train_model()
        LOGGER.info("Training complete: %s", metrics)
    except Exception as exc:  # pylint: disable=broad-except
        LOGGER.exception("Training failed: %s", exc)
        raise


if __name__ == "__main__":
    main()

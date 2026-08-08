"""TensorFlow preprocessing and dataset pipeline utilities."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from .config import BATCH_SIZE, CLASS_NAMES, IMAGE_SIZE, SEED, TEST_DIR, TRAIN_DIR, VAL_DIR, ensure_directories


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


def build_augmentation_pipeline() -> tf.keras.Sequential:
    """Build the training augmentation stack.

    Args:
        None.

    Returns:
        Keras Sequential augmentation model.
    """

    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=SEED),
            tf.keras.layers.RandomRotation(factor=0.10, seed=SEED),
            tf.keras.layers.RandomZoom(height_factor=0.10, width_factor=0.10, seed=SEED),
            tf.keras.layers.RandomContrast(factor=0.10, seed=SEED),
            tf.keras.layers.RandomBrightness(factor=0.10, value_range=(0.0, 1.0), seed=SEED),
        ],
        name="train_augmentation",
    )


def _build_directory_dataset(directory: Path, shuffle: bool) -> tf.data.Dataset:
    """Create a directory-backed TensorFlow dataset.

    Args:
        directory: Dataset directory.
        shuffle: Whether to shuffle records.

    Returns:
        TensorFlow dataset.
    """

    return tf.keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="categorical",
        class_names=CLASS_NAMES,
        color_mode="rgb",
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        shuffle=shuffle,
        seed=SEED,
    )


def _prepare_dataset(
    dataset: tf.data.Dataset,
    training: bool,
    augmentation: tf.keras.Sequential | None = None,
) -> tf.data.Dataset:
    """Normalize and optimize a dataset pipeline.

    Args:
        dataset: Input tf.data.Dataset.
        training: Whether this is the training split.
        augmentation: Optional augmentation model.

    Returns:
        Prepared dataset pipeline.
    """

    rescaler = tf.keras.layers.Rescaling(1.0 / 255.0)

    def process(images: tf.Tensor, labels: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        images = rescaler(images)
        if training and augmentation is not None:
            images = augmentation(images, training=True)
        return images, labels

    return dataset.map(process, num_parallel_calls=tf.data.AUTOTUNE).cache().prefetch(tf.data.AUTOTUNE)


def compute_class_weights_from_directory(train_dir: Path) -> Dict[int, float]:
    """Compute class weights from the training directory.

    Args:
        train_dir: Training split root.

    Returns:
        Mapping from class index to weight.
    """

    labels = []
    class_to_index = {label: index for index, label in enumerate(CLASS_NAMES)}
    for label in CLASS_NAMES:
        class_dir = train_dir / label
        if not class_dir.exists():
            continue
        for image_path in sorted(class_dir.rglob("*")):
            if image_path.is_file():
                labels.append(class_to_index[label])

    if not labels:
        LOGGER.warning("No labels found in %s. Returning uniform class weights.", train_dir)
        return {index: 1.0 for index in range(len(CLASS_NAMES))}

    classes = np.arange(len(CLASS_NAMES))
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=np.array(labels))
    return {int(index): float(weight) for index, weight in enumerate(weights)}


def prepare_datasets() -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, list[str], Dict[int, float]]:
    """Build train, validation, and test datasets.

    Args:
        None.

    Returns:
        Tuple of datasets, class names, and class weights.
    """

    ensure_directories()
    augmentation = build_augmentation_pipeline()

    train_raw = _build_directory_dataset(TRAIN_DIR, shuffle=True)
    val_raw = _build_directory_dataset(VAL_DIR, shuffle=False)
    test_raw = _build_directory_dataset(TEST_DIR, shuffle=False)

    train_ds = _prepare_dataset(train_raw, training=True, augmentation=augmentation)
    val_ds = _prepare_dataset(val_raw, training=False)
    test_ds = _prepare_dataset(test_raw, training=False)
    class_weights = compute_class_weights_from_directory(TRAIN_DIR)

    LOGGER.info("Prepared datasets with classes: %s", CLASS_NAMES)
    LOGGER.info("Computed class weights: %s", class_weights)
    return train_ds, val_ds, test_ds, CLASS_NAMES, class_weights


def main() -> None:
    """Entry point to verify dataset loading.

    Args:
        None.

    Returns:
        None.
    """

    configure_logging()
    try:
        train_ds, val_ds, test_ds, class_names, class_weights = prepare_datasets()
        for name, dataset in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
            batch_images, batch_labels = next(iter(dataset.take(1)))
            LOGGER.info("%s batch shapes: images=%s labels=%s", name, batch_images.shape, batch_labels.shape)
        LOGGER.info("Class names: %s", class_names)
        LOGGER.info("Class weights: %s", class_weights)
    except Exception as exc:  # pylint: disable=broad-except
        LOGGER.exception("Failed to prepare datasets: %s", exc)
        raise


if __name__ == "__main__":
    tf.keras.utils.set_random_seed(SEED)
    main()

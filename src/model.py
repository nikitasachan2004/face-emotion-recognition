"""Hybrid CNN and MobileNetV2 model definition for emotion recognition."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import tensorflow as tf

from .config import DROPOUT_RATE, LABEL_SMOOTHING, NUM_CLASSES, PHASE1_LR, SEED


LOGGER = logging.getLogger(__name__)
CACHED_MOBILENET_WEIGHTS = (
    Path.home()
    / ".keras"
    / "models"
    / "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5"
)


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


def _conv_block(inputs: tf.Tensor, filters: int, block_name: str) -> tf.Tensor:
    """Build a convolution-batchnorm-relu block.

    Args:
        inputs: Input tensor.
        filters: Number of filters.
        block_name: Layer name prefix.

    Returns:
        Output tensor.
    """

    x = tf.keras.layers.Conv2D(filters, (3, 3), padding="same", name=f"{block_name}_conv")(inputs)
    x = tf.keras.layers.BatchNormalization(name=f"{block_name}_bn")(x)
    return tf.keras.layers.ReLU(name=f"{block_name}_relu")(x)


def build_model(num_classes: int = NUM_CLASSES, input_shape: Tuple[int, int, int] = (75, 75, 3)) -> tf.keras.Model:
    """Build and compile the hybrid model.

    Args:
        num_classes: Number of target classes.
        input_shape: Model input shape.

    Returns:
        Compiled Keras model.
    """

    tf.keras.utils.set_random_seed(SEED)
    inputs = tf.keras.Input(shape=input_shape, name="image_input")

    stage_a = _conv_block(inputs, 32, "stage_a_block1")
    stage_a = _conv_block(stage_a, 32, "stage_a_block2")
    stage_a = tf.keras.layers.MaxPooling2D((2, 2), name="stage_a_pool1")(stage_a)
    stage_a = tf.keras.layers.Dropout(0.25, seed=SEED, name="stage_a_dropout1")(stage_a)
    stage_a = _conv_block(stage_a, 64, "stage_a_block3")
    stage_a = _conv_block(stage_a, 64, "stage_a_block4")
    stage_a = tf.keras.layers.MaxPooling2D((2, 2), name="stage_a_pool2")(stage_a)
    stage_a = tf.keras.layers.Dropout(0.25, seed=SEED, name="stage_a_dropout2")(stage_a)
    stage_a = _conv_block(stage_a, 128, "stage_a_block5")
    stage_a = tf.keras.layers.MaxPooling2D((2, 2), name="stage_a_pool3")(stage_a)
    stage_a = tf.keras.layers.Dropout(0.25, seed=SEED, name="stage_a_dropout3")(stage_a)
    stage_a = tf.keras.layers.Flatten(name="stage_a_flatten")(stage_a)

    weights_source = CACHED_MOBILENET_WEIGHTS.as_posix() if CACHED_MOBILENET_WEIGHTS.exists() else "imagenet"
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=weights_source,
        name="mobilenetv2_backbone",
    )
    backbone.trainable = False
    mobilenet_features = backbone(inputs, training=False)
    stage_b = tf.keras.layers.GlobalAveragePooling2D(name="mobilenet_gap")(mobilenet_features)

    fusion = tf.keras.layers.Concatenate(name="feature_fusion")([stage_a, stage_b])
    fusion = tf.keras.layers.Dense(512, activation="relu", name="fusion_dense_512")(fusion)
    fusion = tf.keras.layers.BatchNormalization(name="fusion_bn_512")(fusion)
    fusion = tf.keras.layers.Dropout(DROPOUT_RATE, seed=SEED, name="fusion_dropout_512")(fusion)
    fusion = tf.keras.layers.Dense(256, activation="relu", name="fusion_dense_256")(fusion)
    fusion = tf.keras.layers.BatchNormalization(name="fusion_bn_256")(fusion)
    fusion = tf.keras.layers.Dropout(0.4, seed=SEED, name="fusion_dropout_256")(fusion)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="emotion_output")(fusion)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="hybrid_emotion_model")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE1_LR),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=2, name="top2_acc")],
    )

    model.summary(print_fn=lambda line: LOGGER.info(line))
    LOGGER.info("Total parameters: %s", model.count_params())
    return model


def unfreeze_top_layers(model: tf.keras.Model, num_layers: int = 30) -> tf.keras.Model:
    """Unfreeze the top layers of the MobileNetV2 backbone.

    Args:
        model: Hybrid Keras model.
        num_layers: Number of backbone layers to unfreeze from the end.

    Returns:
        Updated model.
    """

    try:
        backbone = model.get_layer("mobilenetv2_backbone")
    except ValueError as exc:
        raise ValueError("MobileNetV2 backbone not found in model.") from exc

    backbone.trainable = True
    for layer in backbone.layers[:-num_layers]:
        layer.trainable = False
    for layer in backbone.layers[-num_layers:]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True

    LOGGER.info("Unfroze top %d MobileNetV2 layers for fine-tuning.", num_layers)
    return model


def main() -> None:
    """Entry point for building and logging the model summary.

    Args:
        None.

    Returns:
        None.
    """

    configure_logging()
    build_model()


if __name__ == "__main__":
    main()

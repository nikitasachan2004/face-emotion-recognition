"""Prediction utilities for image and webcam-based emotion recognition."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import tensorflow as tf

try:
    from .config import (
        CLASS_NAMES,
        EMOTION_COLORS,
        FACE_DETECTION_MIN_NEIGHBORS,
        FACE_DETECTION_MIN_SIZE,
        FACE_DETECTION_SCALE,
        FINAL_MODEL_H5_PATH,
        IMAGE_SIZE,
    )
except ImportError:
    from config import (  # type: ignore
        CLASS_NAMES,
        EMOTION_COLORS,
        FACE_DETECTION_MIN_NEIGHBORS,
        FACE_DETECTION_MIN_SIZE,
        FACE_DETECTION_SCALE,
        FINAL_MODEL_H5_PATH,
        IMAGE_SIZE,
    )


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


class EmotionPredictor:
    """Reusable predictor for offline images, frames, and live webcam streams."""

    def __init__(self, model_path: Path = FINAL_MODEL_H5_PATH) -> None:
        """Initialize the predictor.

        Args:
            model_path: Path to trained model.

        Returns:
            None.
        """

        self.model_path = Path(model_path)
        self.model = tf.keras.models.load_model(self.model_path.as_posix())
        self.model.trainable = False
        self.class_names = CLASS_NAMES
        self.face_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        if self.face_detector.empty():
            raise RuntimeError("Failed to load Haar cascade for face detection.")
        self._prediction_cache = {}

    def preprocess_face(self, face_roi: np.ndarray) -> np.ndarray:
        """Prepare a face ROI for model inference.

        Args:
            face_roi: Face image array.

        Returns:
            Preprocessed model-ready batch.
        """

        if face_roi.ndim == 2:
            face_rgb = cv2.cvtColor(face_roi, cv2.COLOR_GRAY2RGB)
        else:
            face_rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(face_rgb, IMAGE_SIZE)
        normalized = resized.astype("float32") / 255.0
        return np.expand_dims(normalized, axis=0)

    def preprocess_faces_batch(self, face_rois: list) -> Tuple[np.ndarray, list]:
        """Prepare multiple face ROIs for batch inference.

        Args:
            face_rois: List of face image arrays.

        Returns:
            Tuple of stacked batch tensor and valid indices.
        """

        batch = []
        valid_indices = []
        for idx, face_roi in enumerate(face_rois):
            try:
                if face_roi.ndim == 2:
                    face_rgb = cv2.cvtColor(face_roi, cv2.COLOR_GRAY2RGB)
                else:
                    face_rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(face_rgb, IMAGE_SIZE)
                normalized = resized.astype("float32") / 255.0
                batch.append(normalized)
                valid_indices.append(idx)
            except Exception:
                continue
        return np.array(batch) if batch else np.array([]), valid_indices

    def _predict_roi(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Dict[str, object]:
        """Predict emotion for a face ROI.

        Args:
            frame: Source BGR frame.
            bbox: Bounding box tuple.

        Returns:
            Prediction dictionary.
        """

        x, y, w, h = bbox
        face_roi = frame[y : y + h, x : x + w]
        input_tensor = self.preprocess_face(face_roi)
        probabilities = self.model.predict(input_tensor, verbose=0)[0]
        best_index = int(np.argmax(probabilities))
        return {
            "emotion": self.class_names[best_index],
            "confidence": float(probabilities[best_index]),
            "bbox": bbox,
            "probabilities": probabilities.tolist(),
        }

    def predict_image(self, image_path: str) -> List[Dict[str, object]]:
        """Predict emotions for an image file.

        Args:
            image_path: Path to an image file.

        Returns:
            List of prediction dictionaries.
        """

        image = cv2.imread(str(Path(image_path)))
        if image is None:
            raise FileNotFoundError(f"Could not load image from {image_path}")

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector.detectMultiScale(
            gray,
            scaleFactor=FACE_DETECTION_SCALE,
            minNeighbors=FACE_DETECTION_MIN_NEIGHBORS,
            minSize=FACE_DETECTION_MIN_SIZE,
        )

        predictions: List[Dict[str, object]] = []
        if len(faces) == 0:
            h, w = image.shape[:2]
            predictions.append(self._predict_roi(image, (0, 0, w, h)))
            return predictions

        for bbox in faces:
            predictions.append(self._predict_roi(image, tuple(int(value) for value in bbox)))
        return predictions

    def predict_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Dict[str, object]]]:
        """Predict and annotate emotions for a BGR frame with batch processing.

        Args:
            frame: OpenCV BGR frame.

        Returns:
            Tuple of annotated frame and predictions.
        """

        annotated = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector.detectMultiScale(
            gray,
            scaleFactor=FACE_DETECTION_SCALE,
            minNeighbors=FACE_DETECTION_MIN_NEIGHBORS,
            minSize=FACE_DETECTION_MIN_SIZE,
        )

        predictions: List[Dict[str, object]] = []
        
        if len(faces) == 0:
            h, w = frame.shape[:2]
            prediction = self._predict_roi(frame, (0, 0, w, h))
            predictions.append(prediction)
        elif len(faces) == 1:
            predictions.append(self._predict_roi(frame, tuple(int(value) for value in faces[0])))
        else:
            face_rois = [frame[int(y):int(y+h), int(x):int(x+w)] for x, y, w, h in faces]
            batch_input, valid_indices = self.preprocess_faces_batch(face_rois)
            if len(batch_input) > 0:
                batch_probs = self.model.predict(batch_input, verbose=0)
                for batch_idx, face_idx in enumerate(valid_indices):
                    x, y, w, h = tuple(int(v) for v in faces[face_idx])
                    probabilities = batch_probs[batch_idx]
                    best_index = int(np.argmax(probabilities))
                    predictions.append({
                        "emotion": self.class_names[best_index],
                        "confidence": float(probabilities[best_index]),
                        "bbox": (x, y, w, h),
                        "probabilities": probabilities.tolist(),
                    })

        for prediction in predictions:
            x, y, w, h = prediction["bbox"]
            emotion = prediction["emotion"]
            confidence = prediction["confidence"]
            color = EMOTION_COLORS.get(emotion, (255, 255, 255))

            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            label = f"{emotion}: {confidence:.2f}"
            cv2.putText(annotated, label, (x, max(y - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            bar_width = int(w * confidence)
            cv2.rectangle(annotated, (x, y + h + 5), (x + w, y + h + 18), (50, 50, 50), -1)
            cv2.rectangle(annotated, (x, y + h + 5), (x + bar_width, y + h + 18), color, -1)

        return annotated, predictions

    def run_webcam(self, camera_index: int = 0, window_name: str = "Emotion Recognition") -> None:
        """Run live webcam inference with FPS display.

        Args:
            camera_index: OpenCV camera index.
            window_name: Display window title.

        Returns:
            None.
        """

        capture = cv2.VideoCapture(camera_index)
        if not capture.isOpened():
            raise RuntimeError("Unable to open webcam.")

        previous_time = time.time()
        try:
            while True:
                success, frame = capture.read()
                if not success:
                    LOGGER.warning("Failed to read frame from webcam.")
                    continue

                annotated_frame, _predictions = self.predict_frame(frame)
                current_time = time.time()
                fps = 1.0 / max(current_time - previous_time, 1e-6)
                previous_time = current_time
                cv2.putText(
                    annotated_frame,
                    f"FPS: {fps:.1f}",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )

                cv2.imshow(window_name, annotated_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    screenshot_path = Path.cwd() / f"{window_name.lower().replace(' ', '_')}_screenshot.png"
                    cv2.imwrite(str(screenshot_path), annotated_frame)
                    LOGGER.info("Saved screenshot to %s", screenshot_path)
        finally:
            capture.release()
            cv2.destroyAllWindows()


def main() -> None:
    """Run standalone webcam inference.

    Args:
        None.

    Returns:
        None.
    """

    configure_logging()
    try:
        predictor = EmotionPredictor()
        predictor.run_webcam()
    except Exception as exc:  # pylint: disable=broad-except
        LOGGER.exception("Prediction runtime failed: %s", exc)
        raise


if __name__ == "__main__":
    main()

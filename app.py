"""Streamlit application for real-time facial emotion recognition."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image, ImageDraw

try:
    from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

    WEBRTC_AVAILABLE = True
except Exception:
    WEBRTC_AVAILABLE = False

from src.config import CLASS_NAMES, EMOTION_COLORS, EVALUATION_REPORT_PATH, FINAL_MODEL_H5_PATH, TRAINING_LOG_PHASE2
from src.predict import EmotionPredictor


st.set_page_config(page_title="Emotion Recognition", page_icon="🧠", layout="wide")

@st.cache_data(ttl=3600)
def get_emotion_emojis():
    """Cache emoji mapping."""
    return {
        "Anger": "😠",
        "Contempt": "😒",
        "Disgust": "🤢",
        "Fear": "😨",
        "Happy": "😄",
        "Neutral": "😐",
        "Sad": "😢",
        "Surprise": "😲",
    }

@st.cache_data(ttl=3600)
def get_demo_urls():
    """Cache demo image URLs."""
    return {
        "Anger": "https://dummyimage.com/512x512/751111/ffffff&text=Anger",
        "Contempt": "https://dummyimage.com/512x512/a54e91/ffffff&text=Contempt",
        "Disgust": "https://dummyimage.com/512x512/c57916/ffffff&text=Disgust",
        "Fear": "https://dummyimage.com/512x512/5d2a86/ffffff&text=Fear",
        "Happy": "https://dummyimage.com/512x512/188a3b/ffffff&text=Happy",
        "Neutral": "https://dummyimage.com/512x512/565656/ffffff&text=Neutral",
        "Sad": "https://dummyimage.com/512x512/124c95/ffffff&text=Sad",
        "Surprise": "https://dummyimage.com/512x512/bd9802/ffffff&text=Surprise",
    }

EMOTION_EMOJIS = get_emotion_emojis()
DEMO_IMAGE_URLS = get_demo_urls()


@st.cache_resource
def load_predictor() -> EmotionPredictor:
    """Load the prediction model once per Streamlit session.

    Args:
        None.

    Returns:
        EmotionPredictor instance.
    """

    return EmotionPredictor(model_path=FINAL_MODEL_H5_PATH)


def bgr_to_hex(color: Tuple[int, int, int]) -> str:
    """Convert a BGR tuple to hex color string.

    Args:
        color: BGR color tuple.

    Returns:
        Hex color string.
    """

    b, g, r = color
    return f"#{r:02x}{g:02x}{b:02x}"


def annotate_predictions(image: Image.Image, predictions: List[Dict[str, object]], show_boxes: bool) -> Image.Image:
    """Draw bounding boxes and labels on a PIL image.

    Args:
        image: Input image.
        predictions: Prediction dictionaries.
        show_boxes: Whether to display boxes.

    Returns:
        Annotated image.
    """

    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    for prediction in predictions:
        x, y, w, h = prediction["bbox"]
        color = EMOTION_COLORS.get(prediction["emotion"], (255, 255, 255))
        outline = (color[2], color[1], color[0])
        if show_boxes:
            draw.rectangle((x, y, x + w, y + h), outline=outline, width=4)
        draw.text((x + 4, max(y - 18, 4)), f"{prediction['emotion']} {prediction['confidence']:.2f}", fill=outline)
    return annotated


def build_probability_chart(probabilities: List[float]) -> px.bar:
    """Create an emotion probability bar chart.

    Args:
        probabilities: Model probabilities for eight classes.

    Returns:
        Plotly figure.
    """

    chart_df = pd.DataFrame(
        {
            "Emotion": CLASS_NAMES,
            "Probability": probabilities,
            "Color": [bgr_to_hex(EMOTION_COLORS[name]) for name in CLASS_NAMES],
        }
    )
    figure = px.bar(
        chart_df,
        x="Probability",
        y="Emotion",
        orientation="h",
        color="Emotion",
        color_discrete_map={row["Emotion"]: row["Color"] for _, row in chart_df.iterrows()},
    )
    figure.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10), showlegend=False)
    return figure


def extract_sidebar_metrics() -> Dict[str, str]:
    """Read training metadata for the sidebar.

    Args:
        None.

    Returns:
        Dictionary of display metrics.
    """

    metrics = {
        "architecture": "Hybrid CNN + MobileNetV2",
        "params": "Unavailable",
        "train_accuracy": "Unavailable",
    }
    if FINAL_MODEL_H5_PATH.exists():
        try:
            predictor = load_predictor()
            metrics["params"] = f"{predictor.model.count_params():,}"
        except Exception:
            pass
    if TRAINING_LOG_PHASE2.exists():
        try:
            training_df = pd.read_csv(TRAINING_LOG_PHASE2)
            metrics["train_accuracy"] = f"{training_df['val_accuracy'].max():.2%}"
        except Exception:
            pass
    return metrics


def read_performance_summary() -> Dict[str, str]:
    """Read summary metrics from the evaluation report if present.

    Args:
        None.

    Returns:
        Dictionary of summary strings.
    """

    summary = {"accuracy": "Not available", "weighted_f1": "Not available"}
    if not EVALUATION_REPORT_PATH.exists():
        return summary

    for line in EVALUATION_REPORT_PATH.read_text(encoding="utf-8").splitlines():
        if line.startswith("Overall Accuracy:"):
            summary["accuracy"] = line.split(":", maxsplit=1)[1].strip()
        if line.startswith("Weighted Average F1:"):
            summary["weighted_f1"] = line.split(":", maxsplit=1)[1].strip()
    return summary


def render_sidebar() -> Tuple[float, bool]:
    """Render the Streamlit sidebar.

    Args:
        None.

    Returns:
        Tuple of confidence threshold and bounding-box toggle.
    """

    metrics = extract_sidebar_metrics()
    st.sidebar.markdown("## 🧠 Emotion Vision")
    st.sidebar.write("Production-ready facial emotion recognition dashboard.")
    st.sidebar.metric("Architecture", metrics["architecture"])
    st.sidebar.metric("Total Params", metrics["params"])
    st.sidebar.metric("Best Val Accuracy", metrics["train_accuracy"])
    threshold = st.sidebar.slider("Confidence threshold", 0.30, 0.95, 0.60, 0.05)
    show_boxes = st.sidebar.toggle("Show bounding boxes", value=True)
    st.sidebar.markdown("### About")
    st.sidebar.write(
        "This app uses a hybrid TensorFlow model with a custom CNN front-end and "
        "MobileNetV2 transfer learning for eight-class emotion recognition."
    )
    return threshold, show_boxes


def render_upload_tab(predictor: EmotionPredictor, threshold: float, show_boxes: bool) -> None:
    """Render the upload-image tab with optimized caching.

    Args:
        predictor: Shared predictor instance.
        threshold: Confidence filter threshold.
        show_boxes: Whether to show bounding boxes.

    Returns:
        None.
    """

    uploaded = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png"], key="upload_image")
    if not uploaded:
        return

    if "last_upload" not in st.session_state or st.session_state.last_upload != uploaded.name:
        st.session_state.last_upload = uploaded.name
        st.session_state.predictions = None

    image = Image.open(uploaded).convert("RGB")
    temp_path = Path("uploaded_streamlit_image.png")
    image.save(temp_path)
    
    if st.session_state.predictions is None:
        st.session_state.predictions = predictor.predict_image(temp_path.as_posix())
    
    predictions = st.session_state.predictions
    ranked_predictions = sorted(predictions, key=lambda item: item["confidence"], reverse=True)
    dominant = ranked_predictions[0]
    dominant_probs = dominant["probabilities"]
    annotated = annotate_predictions(image, ranked_predictions, show_boxes)

    col1, col2 = st.columns([1.1, 1.2])
    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)
        st.subheader("Annotated Result")
        st.image(annotated, use_container_width=True)
    with col2:
        st.subheader(f"Dominant Emotion {EMOTION_EMOJIS.get(dominant['emotion'], '🙂')}")
        st.metric("Prediction", dominant["emotion"], f"{dominant['confidence']:.2%}")

        filtered_rows = [
            {
                "Emotion": item["emotion"],
                "Confidence": f"{item['confidence']:.2%}",
                "Rank": rank,
            }
            for rank, item in enumerate(ranked_predictions, start=1)
            if item["confidence"] >= threshold
        ]
        st.subheader("Results Table")
        st.dataframe(pd.DataFrame(filtered_rows or [{
            "Emotion": "No prediction above threshold",
            "Confidence": "0.00%",
            "Rank": "-",
        }]), use_container_width=True, hide_index=True)

        st.subheader("All 8 Emotion Probabilities")
        st.plotly_chart(build_probability_chart(dominant_probs), use_container_width=True)

    temp_path.unlink(missing_ok=True)


def render_demo_tab(predictor: EmotionPredictor, threshold: float, show_boxes: bool) -> None:
    """Render demo/sample image tab with cached results.

    Args:
        predictor: Shared predictor instance.
        threshold: Confidence threshold.
        show_boxes: Whether to show bounding boxes.

    Returns:
        None.
    """

    summary = read_performance_summary()
    metric_col1, metric_col2 = st.columns(2)
    metric_col1.metric("Reported Accuracy", summary["accuracy"])
    metric_col2.metric("Weighted F1", summary["weighted_f1"])

    selected_emotion = st.radio("Choose a demo emotion", CLASS_NAMES, horizontal=True, key="demo_emotion")
    st.image(DEMO_IMAGE_URLS[selected_emotion], caption=f"Demo: {selected_emotion}", use_container_width=True)

    if "demo_cache" not in st.session_state:
        st.session_state.demo_cache = {}
    
    if selected_emotion not in st.session_state.demo_cache:
        dummy_image = Image.new("RGB", (512, 512), color=bgr_to_hex(EMOTION_COLORS[selected_emotion]))
        temp_path = Path("demo_streamlit_image.png")
        dummy_image.save(temp_path)
        predictions = predictor.predict_image(temp_path.as_posix())
        st.session_state.demo_cache[selected_emotion] = predictions
        temp_path.unlink(missing_ok=True)
    
    predictions = st.session_state.demo_cache[selected_emotion]
    dominant = max(predictions, key=lambda item: item["confidence"])
    st.write(f"Predicted emotion: **{dominant['emotion']}** at **{dominant['confidence']:.2%}** confidence.")
    st.plotly_chart(build_probability_chart(dominant["probabilities"]), use_container_width=True)


def render_webcam_tab(predictor: EmotionPredictor) -> None:
    """Render the browser webcam tab.

    Args:
        predictor: Shared predictor instance.

    Returns:
        None.
    """

    if not WEBRTC_AVAILABLE:
        st.info("`streamlit-webrtc` is not available in this environment. Use Tab 3 or install the package and rerun the app.")
        return

    st.write("Enable your webcam and allow browser permissions to start live emotion recognition.")

    class EmotionVideoProcessor(VideoProcessorBase):
        """Frame processor for streamlit-webrtc."""

        def __init__(self) -> None:
            """Initialize state.

            Args:
                None.

            Returns:
                None.
            """

            self.latest_predictions: List[Dict[str, object]] = []

        def recv(self, frame):  # type: ignore[override]
            """Process each incoming frame.

            Args:
                frame: av.VideoFrame object.

            Returns:
                Annotated av.VideoFrame.
            """

            image = frame.to_ndarray(format="bgr24")
            annotated, predictions = predictor.predict_frame(image)
            self.latest_predictions = predictions
            return frame.from_ndarray(annotated, format="bgr24")

    live_col, stats_col = st.columns([1.6, 1.0])
    with live_col:
        context = webrtc_streamer(
            key="emotion-live",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=EmotionVideoProcessor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
    with stats_col:
        st.subheader("Live Emotion Stats")
        if context and context.video_processor:
            live_predictions = context.video_processor.latest_predictions
            if live_predictions:
                top_prediction = max(live_predictions, key=lambda item: item["confidence"])
                st.metric("Current Emotion", top_prediction["emotion"], f"{top_prediction['confidence']:.2%}")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Emotion": item["emotion"],
                                "Confidence": f"{item['confidence']:.2%}",
                            }
                            for item in live_predictions
                        ]
                    ),
                    use_container_width=True,
                )
            else:
                st.write("Waiting for face detections...")


def apply_custom_css() -> None:
    """Apply a dark-accented custom CSS theme.

    Args:
        None.

    Returns:
        None.
    """

    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at top, #1d2738 0%, #0b1018 45%, #05070b 100%);
            color: #f4f7fb;
        }
        .stTabs [data-baseweb="tab"] {
            background: rgba(255,255,255,0.04);
            border-radius: 12px;
            padding: 12px 18px;
            margin-right: 8px;
        }
        .stMetric {
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(0, 194, 255, 0.18);
            border-radius: 16px;
            padding: 12px;
        }
        .block-container {
            padding-top: 1.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Run the Streamlit application with optimized performance.

    Args:
        None.

    Returns:
        None.
    """

    apply_custom_css()
    st.title("Facial Emotion Recognition Studio")
    st.caption("Real-time eight-class emotion analysis with TensorFlow, OpenCV, and Streamlit.")

    if "last_upload" not in st.session_state:
        st.session_state.last_upload = None
        st.session_state.predictions = None
        st.session_state.demo_cache = {}

    threshold, show_boxes = render_sidebar()
    try:
        predictor = load_predictor()
    except Exception as exc:
        st.error(f"Failed to load model from {FINAL_MODEL_H5_PATH}: {exc}")
        st.stop()

    upload_tab, webcam_tab, demo_tab = st.tabs(["Upload Image", "Webcam (Live)", "Demo / Sample Images"])
    with upload_tab:
        render_upload_tab(predictor, threshold, show_boxes)
    with webcam_tab:
        render_webcam_tab(predictor)
    with demo_tab:
        render_demo_tab(predictor, threshold, show_boxes)


if __name__ == "__main__":
    main()

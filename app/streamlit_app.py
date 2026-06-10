"""
Streamlit demo: draw / upload a digit and watch the trained CNN predict it.

Run with::

    streamlit run app/streamlit_app.py

The app loads the best checkpoint saved during training
(``outputs/saved_models/best_dropout_*.keras``). Train the models first via the
notebook or ``python run_experiments.py``.
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

# Make the project root importable when Streamlit runs from anywhere.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import tensorflow as tf  # noqa: E402  (after sys.path tweak)

from src.config import MODELS_DIR  # noqa: E402


st.set_page_config(page_title="Dropout CNN — MNIST Demo", page_icon="✏️")


@st.cache_resource
def list_models() -> dict:
    """Map a friendly label -> checkpoint path for every saved model."""
    paths = sorted(glob.glob(os.path.join(MODELS_DIR, "best_*.keras")))
    models = {}
    for p in paths:
        label = os.path.splitext(os.path.basename(p))[0].replace("best_", "")
        models[label] = p
    return models


@st.cache_resource
def load_model(path: str):
    return tf.keras.models.load_model(path)


def preprocess(image: Image.Image) -> np.ndarray:
    """Convert an uploaded image to a (1, 28, 28, 1) MNIST-style tensor."""
    image = ImageOps.grayscale(image)
    image = ImageOps.invert(image)  # MNIST digits are white-on-black
    image = image.resize((28, 28))
    arr = np.asarray(image).astype("float32") / 255.0
    return arr.reshape(1, 28, 28, 1)


st.title("✏️ Dropout CNN — MNIST Digit Recogniser")
st.caption(
    "A demo of the *Dropout Rate Sensitivity Analysis* project. "
    "Pick a trained model (each was trained with a different dropout rate) "
    "and classify a handwritten digit."
)

models = list_models()
if not models:
    st.warning(
        "No trained models found in `outputs/saved_models/`. "
        "Run the notebook or `python run_experiments.py` first."
    )
    st.stop()

choice = st.selectbox("Trained model (by dropout rate):", list(models.keys()))
model = load_model(models[choice])

uploaded = st.file_uploader("Upload a digit image (PNG/JPG)",
                            type=["png", "jpg", "jpeg"])

if uploaded is not None:
    image = Image.open(uploaded)
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Uploaded image", width=180)

    x = preprocess(image)
    probs = model.predict(x, verbose=0)[0]
    pred = int(np.argmax(probs))

    with col2:
        st.metric("Prediction", str(pred), f"{probs[pred] * 100:.1f}% confident")

    st.subheader("Class probabilities")
    st.bar_chart({str(i): float(probs[i]) for i in range(10)})
else:
    st.info("Upload a 28×28-ish image of a single handwritten digit to begin.")

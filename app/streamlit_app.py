"""
app/streamlit_app.py — Chest X-ray Diagnosis Web App

Run:
    streamlit run app/streamlit_app.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
from torchvision import models

from utils.gradcam import GradCAM, overlay_heatmap, preprocess_image

# ─────────────────────────────────────────────
CLASSES    = ["Normal", "Pneumonia", "COVID-19"]
MODEL_PATH = "models/best_model.pth"
# ─────────────────────────────────────────────


st.set_page_config(
    page_title="Chest X-ray AI Diagnosis",
    page_icon="🫁",
    layout="centered"
)

st.title("🫁 Chest X-ray AI Diagnosis")
st.markdown(
    "Upload a chest X-ray image. The model will classify it as "
    "**Normal**, **Pneumonia**, or **COVID-19**, and generate a "
    "**Grad-CAM heatmap** showing the regions influencing the decision."
)
st.divider()


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(
            f"Model not found at `{MODEL_PATH}`. "
            "Please train first:\n```\npython train.py\n```"
        )
        return None
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model


model = load_model()

uploaded = st.file_uploader(
    "Upload Chest X-ray (JPG / PNG)", type=["jpg", "jpeg", "png"]
)

if uploaded and model:
    # Save temp file
    tmp_path = f"/tmp/{uploaded.name}"
    with open(tmp_path, "wb") as f:
        f.write(uploaded.read())

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original X-ray")
        st.image(tmp_path, use_column_width=True)

    with st.spinner("Analyzing..."):
        img_tensor = preprocess_image(tmp_path)
        grad_cam   = GradCAM(model)
        cam, pred  = grad_cam.generate(img_tensor)

        with torch.no_grad():
            logits = model(img_tensor)
            probs  = F.softmax(logits, dim=1)[0].numpy()

        overlaid     = overlay_heatmap(tmp_path, cam, alpha=0.45)
        overlaid_rgb = cv2.cvtColor(overlaid, cv2.COLOR_BGR2RGB)

    label      = CLASSES[pred]
    confidence = probs[pred] * 100

    with col2:
        st.subheader("Grad-CAM Heatmap")
        st.image(overlaid_rgb, use_column_width=True)

    st.divider()

    # Result badge
    color = {"Normal": "green", "Pneumonia": "orange", "COVID-19": "red"}.get(label, "blue")
    st.markdown(
        f"### Prediction: :{color}[**{label}**]  —  {confidence:.1f}% confidence"
    )

    # Probability bar chart
    st.subheader("Class Probabilities")
    for cls, prob in zip(CLASSES, probs):
        st.progress(float(prob), text=f"{cls}: {prob*100:.1f}%")

    st.caption(
        "⚠️ This tool is for research and educational purposes only. "
        "Not a substitute for professional medical diagnosis."
    )

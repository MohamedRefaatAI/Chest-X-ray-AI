"""
inference.py — Predict a single X-ray image + show Grad-CAM heatmap

Usage:
    python inference.py --image path/to/xray.jpg --model models/best_model.pth
"""

import argparse
import torch
import torch.nn.functional as F
from torchvision import models
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import cv2

from utils.gradcam import GradCAM, overlay_heatmap, preprocess_image

CLASSES = ["Normal", "Pneumonia", "COVID"]


def load_model(model_path, num_classes=3):
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model


def predict(image_path, model_path="models/best_model.pth"):
    model      = load_model(model_path)
    img_tensor = preprocess_image(image_path)

    # ── Grad-CAM ──
    grad_cam  = GradCAM(model)
    cam, pred = grad_cam.generate(img_tensor)
    label     = CLASSES[pred]

    # Confidence scores
    with torch.no_grad():
        logits = model(img_tensor)
        probs  = F.softmax(logits, dim=1)[0].numpy()

    print(f"\n[Result] Prediction : {label}")
    for i, cls in enumerate(CLASSES):
        print(f"         {cls:12s}: {probs[i]*100:.1f}%")

    # ── Visualization ──
    overlaid = overlay_heatmap(image_path, cam)
    overlaid_rgb = cv2.cvtColor(overlaid, cv2.COLOR_BGR2RGB)
    original = cv2.cvtColor(cv2.resize(cv2.imread(image_path), (224, 224)),
                             cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(original);    axes[0].set_title("Original X-ray");  axes[0].axis("off")
    axes[1].imshow(overlaid_rgb); axes[1].set_title(f"Grad-CAM — {label}"); axes[1].axis("off")
    plt.suptitle(f"Prediction: {label}  ({probs[pred]*100:.1f}% confidence)", fontsize=13)
    plt.tight_layout()
    plt.savefig("gradcam_result.png", dpi=150)
    plt.show()
    print("[Saved] gradcam_result.png")

    return label, probs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="Path to X-ray image")
    parser.add_argument("--model", type=str, default="models/best_model.pth")
    args = parser.parse_args()

    predict(args.image, args.model)

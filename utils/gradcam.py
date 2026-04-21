"""
Grad-CAM implementation for ResNet50.
Generates heatmaps that show which regions the model focused on.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]


class GradCAM:
    def __init__(self, model, target_layer=None):
        self.model = model
        self.model.eval()

        # Default: last conv block of ResNet50
        self.target_layer = target_layer or model.layer4[-1]

        self.gradients = None
        self.activations = None

        # Register hooks
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, img_tensor, class_idx=None):
        """
        img_tensor: (1, 3, 224, 224) normalized tensor
        Returns: numpy heatmap (H, W) in [0, 1]
        """
        output = self.model(img_tensor)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        score = output[0, class_idx]
        score.backward()

        # Pool gradients across channels
        pooled_grads = self.gradients.mean(dim=[0, 2, 3])

        # Weight activations
        cam = self.activations[0]
        for i, w in enumerate(pooled_grads):
            cam[i] *= w

        cam = cam.mean(dim=0).numpy()
        cam = np.maximum(cam, 0)  # ReLU

        # Normalize to [0, 1]
        if cam.max() > 0:
            cam /= cam.max()

        return cam, class_idx


def overlay_heatmap(original_img_path, cam, alpha=0.5):
    """
    Overlays Grad-CAM heatmap on original image.
    Returns: BGR numpy array (for cv2 display or saving)
    """
    img = cv2.imread(original_img_path)
    img = cv2.resize(img, (224, 224))

    heatmap = cv2.resize(cam, (224, 224))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    overlaid = cv2.addWeighted(img, 1 - alpha, heatmap, alpha, 0)
    return overlaid


def preprocess_image(image_path):
    """Load and preprocess a single image for inference."""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    img = Image.open(image_path).convert("RGB")
    return transform(img).unsqueeze(0)

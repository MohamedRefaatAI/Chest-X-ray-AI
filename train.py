"""
train.py — Full training pipeline for Chest X-ray Classification
Model   : ResNet50 (Transfer Learning)
Classes : Normal / Pneumonia / COVID-19
Device  : CPU (auto-switches to CUDA if available)

Usage:
    python train.py --data_dir data/ --epochs 10 --batch_size 16
"""

import os
import argparse
import time
import copy

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from torchvision import models

from utils.dataset import get_dataloaders

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
CLASSES   = ["Normal", "Pneumonia", "COVID"]
NUM_CLASS = len(CLASSES)


def build_model(num_classes=NUM_CLASS, pretrained=True):
    """Load ResNet50 and replace final FC layer."""
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    model   = models.resnet50(weights=weights)

    # Freeze all layers first
    for param in model.parameters():
        param.requires_grad = False

    # Replace & unfreeze final classifier
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    for param in model.fc.parameters():
        param.requires_grad = True

    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds         = outputs.argmax(dim=1)
        correct      += (preds == labels).sum().item()
        total        += images.size(0)

        if (batch_idx + 1) % 5 == 0:
            print(f"  Step [{batch_idx+1}/{len(loader)}]  "
                  f"Loss: {loss.item():.4f}")

    epoch_loss = running_loss / total
    epoch_acc  = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs        = model(images)
        loss           = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        preds         = outputs.argmax(dim=1)
        correct      += (preds == labels).sum().item()
        total        += images.size(0)

    return running_loss / total, correct / total


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Using device: {device}")

    # ── Data ──
    train_loader, val_loader, classes = get_dataloaders(
        args.data_dir, batch_size=args.batch_size
    )

    # ── Model ──
    model     = build_model(num_classes=len(classes), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.fc.parameters(), lr=args.lr)
    scheduler = StepLR(optimizer, step_size=5, gamma=0.5)

    best_acc   = 0.0
    best_model = copy.deepcopy(model.state_dict())
    os.makedirs("models", exist_ok=True)

    # ── Training loop ──
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        print(f"\n{'='*50}")
        print(f"Epoch [{epoch}/{args.epochs}]")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        print(f"  Train  loss: {train_loss:.4f}  acc: {train_acc*100:.1f}%")
        print(f"  Val    loss: {val_loss:.4f}  acc: {val_acc*100:.1f}%")
        print(f"  Time: {elapsed:.1f}s")

        # Save best model
        if val_acc > best_acc:
            best_acc   = val_acc
            best_model = copy.deepcopy(model.state_dict())
            torch.save(best_model, "models/best_model.pth")
            print(f"  ✅ New best model saved! Val Acc: {best_acc*100:.1f}%")

    print(f"\n[Train] Finished. Best Val Accuracy: {best_acc*100:.1f}%")
    print("[Train] Model saved at models/best_model.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chest X-ray Classifier Training")
    parser.add_argument("--data_dir",   type=str,   default="data",  help="Path to data/ folder")
    parser.add_argument("--epochs",     type=int,   default=10,      help="Number of epochs")
    parser.add_argument("--batch_size", type=int,   default=16,      help="Batch size")
    parser.add_argument("--lr",         type=float, default=0.0001,  help="Learning rate")
    args = parser.parse_args()

    train(args)

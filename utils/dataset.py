"""
Dataset loader for Chest X-ray classification.
Supports: Normal / Pneumonia / COVID-19
Expected folder structure:
    data/
      train/
        Normal/
        Pneumonia/
        COVID/
      val/
        Normal/
        Pneumonia/
        COVID/
"""

import os
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


CLASSES = ["Normal", "Pneumonia", "COVID"]
IMG_SIZE = 224

# ImageNet normalization stats
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]


def get_transforms(mode="train"):
    if mode == "train":
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    else:  # val / test
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])


def get_dataloaders(data_dir, batch_size=16, num_workers=0):
    """
    Returns train and val DataLoaders.
    data_dir must contain 'train/' and 'val/' sub-folders.
    """
    train_dir = os.path.join(data_dir, "train")
    val_dir   = os.path.join(data_dir, "val")

    train_dataset = datasets.ImageFolder(train_dir, transform=get_transforms("train"))
    val_dataset   = datasets.ImageFolder(val_dir,   transform=get_transforms("val"))

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size,
                              shuffle=False, num_workers=num_workers)

    print(f"[Dataset] Train: {len(train_dataset)} images | Val: {len(val_dataset)} images")
    print(f"[Dataset] Classes: {train_dataset.classes}")

    return train_loader, val_loader, train_dataset.classes

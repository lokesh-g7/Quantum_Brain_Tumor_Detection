from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from configs.config import (
    IMAGE_SIZE,
    BATCH_SIZE,
)

from src.preprocessing.custom_transform import AdvancedPreprocessing


# ==========================================================
# Advanced Preprocessing
# ==========================================================

advanced = AdvancedPreprocessing()


# ==========================================================
# Dataset Paths
# ==========================================================

TRAIN_DIR = Path("data/split/train")
VAL_DIR = Path("data/split/val")


# ==========================================================
# Train Transform
# ==========================================================

train_transform = transforms.Compose([

    advanced,

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(10),

    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# ==========================================================
# Validation Transform
# ==========================================================

val_transform = transforms.Compose([

    advanced,

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# ==========================================================
# Dataset
# ==========================================================

train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=val_transform
)


# ==========================================================
# DataLoader
# ==========================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)


# ==========================================================
# Test DataLoader
# ==========================================================

if __name__ == "__main__":

    print("=" * 60)
    print("FINAL DATA LOADER READY")
    print("=" * 60)

    print(f"Train Images : {len(train_dataset)}")
    print(f"Validation Images : {len(val_dataset)}")
    print(f"Classes : {train_dataset.classes}")

    images, labels = next(iter(train_loader))

    print(images.shape)
    print(labels.shape)

    print("=" * 60)
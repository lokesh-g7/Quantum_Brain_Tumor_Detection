from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DATASET_PATH = Path("data/raw/Brain_Tumor_MRI_Dataset")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


def get_dataloader(mode, batch_size=32):
    if mode.lower() == "train":
        dataset = datasets.ImageFolder(
            DATASET_PATH / "Training",
            transform=transform
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True
        )

    elif mode.lower() == "test":
        dataset = datasets.ImageFolder(
            DATASET_PATH / "Testing",
            transform=transform
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False
        )

    else:
        raise ValueError("mode must be 'train' or 'test'")
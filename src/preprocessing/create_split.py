from pathlib import Path
import shutil
from sklearn.model_selection import train_test_split

SOURCE = Path("data/raw/Brain_Tumor_MRI_Dataset/Training")
DEST = Path("data/split")

TRAIN_DEST = DEST / "train"
VAL_DEST = DEST / "val"

SEED = 42
VAL_SIZE = 0.2


def copy_images(files, destination):
    destination.mkdir(parents=True, exist_ok=True)

    for file in files:
        shutil.copy(file, destination / file.name)


print("=" * 60)
print("Creating Stratified Train / Validation Split")
print("=" * 60)

classes = sorted([c for c in SOURCE.iterdir() if c.is_dir()])

for cls in classes:

    images = list(cls.glob("*"))

    train_imgs, val_imgs = train_test_split(
        images,
        test_size=VAL_SIZE,
        random_state=SEED,
        shuffle=True
    )

    copy_images(train_imgs, TRAIN_DEST / cls.name)
    copy_images(val_imgs, VAL_DEST / cls.name)

    print(f"{cls.name}")
    print(f" Train : {len(train_imgs)}")
    print(f" Validation : {len(val_imgs)}")
    print()

print("=" * 60)
print("Dataset Split Completed")
print("=" * 60)
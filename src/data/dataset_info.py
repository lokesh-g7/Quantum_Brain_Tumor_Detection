from pathlib import Path
from PIL import Image

# Dataset Path
DATASET_PATH = Path("data/raw/Brain_Tumor_MRI_Dataset")

# Training and Testing folders
folders = ["Training", "Testing"]

print("=" * 60)
print("      DATASET VALIDATION REPORT")
print("=" * 60)

total_images = 0

for folder in folders:
    folder_path = DATASET_PATH / folder

    print(f"\n{folder} Dataset")
    print("-" * 40)

    if not folder_path.exists():
        print(f"{folder} folder not found!")
        continue

    classes = sorted([x for x in folder_path.iterdir() if x.is_dir()])

    for cls in classes:

        images = list(cls.glob("*"))

        count = len(images)

        total_images += count

        corrupted = 0

        for img_path in images:
            try:
                img = Image.open(img_path)
                img.verify()
            except Exception:
                corrupted += 1

        print(f"{cls.name:15} Images : {count:5} | Corrupted : {corrupted}")

print("\n" + "=" * 60)
print(f"Total Images : {total_images}")
print("=" * 60)
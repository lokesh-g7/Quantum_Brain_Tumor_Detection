from sklearn.model_selection import train_test_split
import os
import shutil


class DatasetPartition:

    def __init__(self):
        pass

    def split_dataset(
        self,
        source_dir,
        train_dir,
        val_dir,
        test_size=0.2,
        random_state=42
    ):

        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(val_dir, exist_ok=True)

        classes = os.listdir(source_dir)

        for cls in classes:

            class_path = os.path.join(source_dir, cls)

            if not os.path.isdir(class_path):
                continue

            images = os.listdir(class_path)

            train_imgs, val_imgs = train_test_split(
                images,
                test_size=test_size,
                random_state=random_state
            )

            os.makedirs(
                os.path.join(train_dir, cls),
                exist_ok=True
            )

            os.makedirs(
                os.path.join(val_dir, cls),
                exist_ok=True
            )

            for img in train_imgs:

                shutil.copy(
                    os.path.join(class_path, img),
                    os.path.join(train_dir, cls, img)
                )

            for img in val_imgs:

                shutil.copy(
                    os.path.join(class_path, img),
                    os.path.join(val_dir, cls, img)
                )

        print("Dataset partition completed.")
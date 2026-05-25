import os
import torch
import numpy as np
import config
from torch.utils.data import Dataset, DataLoader
from PIL import Image


MAX_PIXEL_SIDE = 2048


class ArtDataset(Dataset):
    def __init__(self, data_dir, classes, transform=None):

        self.data_dir = data_dir
        self.transform = transform

        # class -> index
        self.class_to_idx = {
            cls_name: idx
            for idx, cls_name in enumerate(classes)
        }

        self.image_paths = []
        self.labels = []

        for cls_name in classes:

            class_folder = os.path.join(data_dir, cls_name)

            if not os.path.isdir(class_folder):
                continue

            for file_name in os.listdir(class_folder):

                if file_name.lower().endswith(
                    (".jpg", ".jpeg", ".png")
                ):
                    self.image_paths.append(
                        os.path.join(class_folder, file_name)
                    )

                    self.labels.append(
                        self.class_to_idx[cls_name]
                    )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):

        img_path = self.image_paths[idx]

        label = torch.tensor(
            self.labels[idx],
            dtype=torch.long
        )

        try:
            image = Image.open(img_path).convert("RGB")

            # Limit huge images to prevent OOM before transforms
            w, h = image.size
            if max(w, h) > MAX_PIXEL_SIDE:
                scale = MAX_PIXEL_SIDE / max(w, h)
                image = image.resize(
                    (int(w * scale), int(h * scale)),
                    Image.LANCZOS
                )

            image = np.array(image)

            if self.transform:
                image = self.transform(image=image)["image"]

            return image, label

        except Exception as e:

            print(f"[Dataset error] {img_path}: {e}")

            new_idx = (idx + 1) % len(self)
            return self.__getitem__(new_idx)


def create_dataloaders(
    base_dir,
    classes,
    train_transform,
    val_transform,
    batch_size= config.BATCH_SIZE,
    num_workers=2,
    pin_memory=True
):

    train_dir = os.path.join(base_dir, "train")
    val_dir = os.path.join(base_dir, "val")
    test_dir = os.path.join(base_dir, "test")

    train_dataset = ArtDataset(
        train_dir,
        classes,
        transform=train_transform
    )

    val_dataset = ArtDataset(
        val_dir,
        classes,
        transform=val_transform
    )

    test_dataset = ArtDataset(
        test_dir,
        classes,
        transform=val_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    return (
        train_dataset,
        val_dataset,
        test_dataset,
        train_loader,
        val_loader,
        test_loader
    )
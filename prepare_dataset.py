import os
import random
import shutil
from tqdm import tqdm
import config

def split_dataset(
    original_data_dir,
    base_dir,
    selected_classes,
    train_ratio= config.TRAIN_RATIO,
    val_ratio=config.VAL_RATIO,
    max_images_per_class= config.MAX_IMAGES_PER_CLASS
):
    """
    Создает структуру:

    base_dir/
        train/
        val/
        test/
    """

    if os.path.exists(base_dir):
        shutil.rmtree(base_dir)

    splits = ["train", "val", "test"]

    for split in splits:
        os.makedirs(os.path.join(base_dir, split), exist_ok=True)

    final_counts = {}

    for class_name in tqdm(selected_classes, desc="Processing classes"):

        for split in splits:
            os.makedirs(
                os.path.join(base_dir, split, class_name),
                exist_ok=True
            )

        src_folder = os.path.join(original_data_dir, class_name)

        all_images = [
            img for img in os.listdir(src_folder)
            if img.lower().endswith(
                (".jpg", ".jpeg", ".png")
            )
        ]

        random.shuffle(all_images)

        images_to_process = all_images[:max_images_per_class]

        num_images = len(images_to_process)

        train_end = int(train_ratio * num_images)
        val_end = train_end + int(val_ratio * num_images)

        split_assignments = {
            "train": images_to_process[:train_end],
            "val": images_to_process[train_end:val_end],
            "test": images_to_process[val_end:]
        }

        final_counts[class_name] = {}

        for split, images in split_assignments.items():

            dst_dir = os.path.join(
                base_dir,
                split,
                class_name
            )

            for img in images:
                shutil.copy(
                    os.path.join(src_folder, img),
                    os.path.join(dst_dir, img)
                )

            final_counts[class_name][split] = len(images)

    return final_counts


def print_split_summary(final_counts):

    print("\nDataset split summary:\n")

    for class_name, counts in final_counts.items():

        total = (
            counts["train"]
            + counts["val"]
            + counts["test"]
        )

        print(
            f"{class_name}: "
            f"{total} "
            f"(train={counts['train']}, "
            f"val={counts['val']}, "
            f"test={counts['test']})"
        )
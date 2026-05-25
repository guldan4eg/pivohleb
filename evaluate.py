import numpy as np
import torch
from datasets import ArtDataset


def evaluate_test_set(
    model,
    test_loader,
    device
):
    model.eval()

    all_images = []
    all_preds = []
    all_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            preds = outputs.argmax(dim=1)

            all_images.extend(images.cpu())
            all_preds.extend(preds.cpu())
            all_labels.extend(labels.cpu())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    accuracy = (
        np.sum(all_preds == all_labels)
        / len(all_labels)
    )

    print(
        f"Test Accuracy: "
        f"{accuracy:.4f}"
    )

    return (
        all_images,
        all_preds,
        all_labels,
        accuracy
    )


def evaluate_test_set_tta(
    model,
    test_dataset,
    tta_transforms,
    device,
    batch_size=32
):
    model.eval()

    raw_paths = test_dataset.image_paths
    true_labels = test_dataset.labels

    all_logits = None

    for t_idx, transform in enumerate(tta_transforms):

        tta_dataset = ArtDataset.__new__(ArtDataset)
        tta_dataset.image_paths = raw_paths
        tta_dataset.labels = true_labels
        tta_dataset.transform = transform
        tta_dataset.data_dir = test_dataset.data_dir
        tta_dataset.class_to_idx = test_dataset.class_to_idx

        loader = torch.utils.data.DataLoader(
            tta_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )

        batch_logits = []

        with torch.no_grad():
            for images, labels in loader:
                images = images.to(device)
                outputs = model(images)
                batch_logits.append(outputs.cpu())

        logits = torch.cat(batch_logits, dim=0)

        if all_logits is None:
            all_logits = logits
        else:
            all_logits = all_logits + logits

        print(f"  TTA pass {t_idx + 1}/{len(tta_transforms)} done")

    avg_logits = all_logits / len(tta_transforms)
    preds = avg_logits.argmax(dim=1).numpy()
    labels_arr = np.array(true_labels)

    accuracy = np.sum(preds == labels_arr) / len(labels_arr)

    print(f"Test Accuracy (TTA, {len(tta_transforms)} passes): {accuracy:.4f}")

    all_images = []
    base_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    with torch.no_grad():
        for images, _ in base_loader:
            all_images.extend(images)

    return (
        all_images,
        preds,
        labels_arr,
        accuracy
    )

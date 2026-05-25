import numpy as np
import torch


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
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torchvision

from sklearn.metrics import confusion_matrix


def show_batch(loader, title):

    images, labels = next(iter(loader))

    grid = torchvision.utils.make_grid(
        images[:8],
        nrow=4
    )

    grid = unnormalize(grid)

    plt.figure(figsize=(10, 5))

    plt.imshow(
        grid.permute(1, 2, 0).numpy()
    )

    plt.title(title)

    plt.axis("off")

    plt.show()
def plot_history(history):

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)

    plt.plot(
        history["train_loss"],
        label="Train Loss"
    )

    plt.plot(
        history["val_loss"],
        label="Val Loss"
    )

    plt.title("Loss")

    plt.legend()

    plt.subplot(1, 2, 2)

    plt.plot(
        history["train_acc"],
        label="Train Acc"
    )

    plt.plot(
        history["val_acc"],
        label="Val Acc"
    )

    plt.title("Accuracy")

    plt.legend()

    plt.tight_layout()

    plt.show()
def plot_confusion_matrix(
    labels,
    preds,
    class_names
):

    cm = confusion_matrix(
        labels,
        preds
    )

    plt.figure(figsize=(14, 8))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.xlabel("Predicted")

    plt.ylabel("True")

    plt.title("Confusion Matrix")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.show()

def unnormalize(img_tensor):

    mean = torch.tensor(
        [0.485, 0.456, 0.406]
    ).view(3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(3, 1, 1)
    img_tensor = img_tensor * std + mean
    return img_tensor.clamp(0, 1)

def show_samples(
    images,
    labels,
    preds,
    class_names,
    correct=True,
    n=5
):

    labels = np.array(labels)
    preds = np.array(preds)

    if correct:

        indices = np.where(
            labels == preds
        )[0]

        title = "Correct Predictions"

    else:

        indices = np.where(
            labels != preds
        )[0]

        title = "Wrong Predictions"

    if len(indices) == 0:

        print("No samples found")

        return

    sampled = np.random.choice(
        indices,
        size=min(n, len(indices)),
        replace=False
    )

    plt.figure(figsize=(15, 3))

    for i, idx in enumerate(sampled):

        image = unnormalize(
            images[idx]
        )

        image = (
            image
            .permute(1, 2, 0)
            .numpy()
        )

        true_class = class_names[
            labels[idx]
        ]

        pred_class = class_names[
            preds[idx]
        ]

        plt.subplot(1, n, i + 1)

        plt.imshow(image)

        plt.axis("off")

        if correct:

            plt.title(true_class)

        else:

            plt.title(
                f"{pred_class}\n→ {true_class}"
            )

    plt.suptitle(title)

    plt.tight_layout()

    plt.show()
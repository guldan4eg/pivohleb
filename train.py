import torch
from tqdm import tqdm
from model import (
    unfreeze_model,
    create_optimizer, create_scheduler
)


def evaluate(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    running_loss = 0.0

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            running_loss += (
                loss.item() * labels.size(0)
            )

            preds = outputs.argmax(1)

            correct += (
                preds == labels
            ).sum().item()

            total += labels.size(0)

    loss = running_loss / total

    acc = correct / total

    return loss, acc

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
):

    model.train()

    running_loss = 0.0

    correct = 0
    total = 0

    for images, labels in tqdm(loader):

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item() * labels.size(0)
        )

        preds = outputs.argmax(1)

        correct += (
            preds == labels
        ).sum().item()

        total += labels.size(0)

    loss = running_loss / total

    acc = correct / total

    return loss, acc

def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    scheduler,
    criterion,
    device,
    epochs,
    callbacks=None,
    unfreeze_epoch=11
):

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }

    callbacks = callbacks or []

    for cb in callbacks:
        cb.on_train_start()
    best_acc = 0
    for epoch in range(epochs):

        print(
            f"\nEpoch {epoch+1}/{epochs}"
        )

        if epoch == unfreeze_epoch:
            model = unfreeze_model(model, 1)
            optimizer = create_optimizer(model)
            scheduler = create_scheduler(optimizer, epochs - epoch)

        elif epoch == 16:
            model = unfreeze_model(model, 2)
            optimizer = create_optimizer(model)
            scheduler = create_scheduler(optimizer, epochs - epoch)

        train_loss, train_acc = (
            train_one_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                device,
            )
        )

        val_loss, val_acc = (
            evaluate(
                model,
                val_loader,
                criterion,
                device
            )
        )

        scheduler.step()

        history["train_loss"].append(
            train_loss
        )

        history["train_acc"].append(
            train_acc
        )

        history["val_loss"].append(
            val_loss
        )

        history["val_acc"].append(
            val_acc
        )

        logs = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "model": model
        }

        for cb in callbacks:
            cb.on_epoch_end(
                epoch,
                logs
            )

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f}"
        )

        print(
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

        if any(
            getattr(cb, "early_stop", False)
            for cb in callbacks
        ):
            break

        if val_acc > best_acc:
            best_acc = val_acc

            torch.save(
                model.state_dict(),
                "best_model.pt"
            )
    for cb in callbacks:
        cb.on_train_end()

    return history
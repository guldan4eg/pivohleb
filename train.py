import torch
import numpy as np
from tqdm import tqdm
from model import (
    unfreeze_model,
    create_optimizer, create_scheduler
)


def mixup_data(x, y, alpha=0.2):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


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
    use_mixup=True,
    mixup_alpha=0.2,
    max_grad_norm=1.0
):

    model.train()

    running_loss = 0.0

    correct = 0
    total = 0

    for images, labels in tqdm(loader):

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        if use_mixup:
            mixed_images, y_a, y_b, lam = mixup_data(images, labels, mixup_alpha)
            outputs = model(mixed_images)
            loss = mixup_criterion(criterion, outputs, y_a, y_b, lam)
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)

        optimizer.step()

        running_loss += (
            loss.item() * labels.size(0)
        )

        if use_mixup:
            preds = outputs.argmax(1)
            correct += (lam * (preds == y_a).sum().item()
                        + (1 - lam) * (preds == y_b).sum().item())
        else:
            preds = outputs.argmax(1)
            correct += (
                preds == labels
            ).sum().item()

        total += labels.size(0)

    loss = running_loss / total

    acc = correct / total

    return loss, acc

def warmup_lr(optimizer, epoch, warmup_epochs, base_lrs):
    if epoch < warmup_epochs:
        factor = (epoch + 1) / warmup_epochs
        for param_group, base_lr in zip(optimizer.param_groups, base_lrs):
            param_group['lr'] = base_lr * factor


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
    unfreeze_layer4_epoch=6,
    unfreeze_layer3_epoch=14,
    warmup_epochs=2,
    use_mixup=True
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
    epochs_since_unfreeze = 0
    base_lrs = [pg['lr'] for pg in optimizer.param_groups]

    for epoch in range(epochs):

        print(
            f"\nEpoch {epoch+1}/{epochs}"
        )

        if epoch == unfreeze_layer4_epoch:
            print("Unfreezing layer4...")
            model = unfreeze_model(model, 1)
            optimizer = create_optimizer(model)
            scheduler = create_scheduler(optimizer, epochs - epoch)
            base_lrs = [pg['lr'] for pg in optimizer.param_groups]
            epochs_since_unfreeze = 0

        elif epoch == unfreeze_layer3_epoch:
            print("Unfreezing layer3...")
            model = unfreeze_model(model, 2)
            optimizer = create_optimizer(model)
            scheduler = create_scheduler(optimizer, epochs - epoch)
            base_lrs = [pg['lr'] for pg in optimizer.param_groups]
            epochs_since_unfreeze = 0

        warmup_lr(optimizer, epochs_since_unfreeze, warmup_epochs, base_lrs)

        train_loss, train_acc = (
            train_one_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                device,
                use_mixup=use_mixup,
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

        if epochs_since_unfreeze >= warmup_epochs:
            scheduler.step()

        epochs_since_unfreeze += 1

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

        current_lrs = [pg['lr'] for pg in optimizer.param_groups]
        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f}"
        )

        print(
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

        print(
            f"LR: head={current_lrs[0]:.2e}, "
            f"backbone={current_lrs[1]:.2e}"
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
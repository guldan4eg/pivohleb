import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models


def build_resnet50(num_classes=10, dropout=0.5):

    model = models.resnet50(weights="DEFAULT")

    # Freeze backbone
    for param in model.parameters():
        param.requires_grad = False

    model_in_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(dropout),  # ← сильнее (было 0.5)
        nn.Linear(model_in_features, num_classes)
    )

    return model


def unfreeze_model(model, unfreeze_depth):
    """
    Размораживает последние N блоков ResNet.
    unfreeze_depth=1: только layer4
    unfreeze_depth=2: layer4 + layer3
    unfreeze_depth=3: layer4 + layer3 + layer2
    """
    # Размораживаем голову (всегда)
    for param in model.fc.parameters():
        param.requires_grad = True

    # Размораживаем последние блоки
    if unfreeze_depth >= 1:
        for p in model.layer4.parameters():
            p.requires_grad = True
    if unfreeze_depth >= 2:
        for p in model.layer3.parameters():
            p.requires_grad = True
    return model


def create_optimizer(model):

    optimizer = torch.optim.AdamW(
        [
            {
                "params": model.fc.parameters(),
                "lr": 1e-3
            },
            {
                "params": [
                    p for n, p in model.named_parameters()
                    if "fc" not in n and p.requires_grad
                ],
                "lr": 1e-5
            }
        ],
        weight_decay=0.03
    )

    return optimizer


def create_scheduler(optimizer, epochs):

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    return scheduler


def create_loss():

    return nn.CrossEntropyLoss(
        label_smoothing=0.1
    )


def print_model_summary(model):

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nModel Summary")
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")
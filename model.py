import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models


def build_resnet(num_classes=10, dropout=0.3, arch="resnet152"):

    if arch == "resnet152":
        model = models.resnet152(weights="DEFAULT")
    elif arch == "resnet101":
        model = models.resnet101(weights="DEFAULT")
    else:
        model = models.resnet50(weights="DEFAULT")

    # Freeze backbone
    for param in model.parameters():
        param.requires_grad = False

    model_in_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Linear(model_in_features, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(512, num_classes)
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


def create_optimizer(model, head_lr=5e-4, backbone_lr=4e-5, weight_decay=0.01):

    optimizer = torch.optim.AdamW(
        [
            {
                "params": model.fc.parameters(),
                "lr": head_lr
            },
            {
                "params": [
                    p for n, p in model.named_parameters()
                    if "fc" not in n and p.requires_grad
                ],
                "lr": backbone_lr
            }
        ],
        weight_decay=weight_decay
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
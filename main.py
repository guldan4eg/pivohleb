import torch

from config import *

from prepare_dataset import (
    split_dataset,
    print_split_summary
)

from transforms import (
    get_train_transform,
    get_val_transform
)

from datasets import (
    create_dataloaders
)

from model import (
    build_resnet50,
    create_optimizer,
    create_scheduler,
    create_loss,
    print_model_summary
)

from callbacks import (
    ModelCheckpoint,
    EarlyStopping
)

from train import train_model

from evaluate import (
    evaluate_test_set
)

from visualization import (
    show_batch,
    plot_history,
    plot_confusion_matrix,
    show_samples
)


def main():

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    # --------------------
    # Dataset Split
    # --------------------

    counts = split_dataset(
        ORIGINAL_DATA_DIR,
        BASE_DIR,
        SELECTED_CLASSES,
        TRAIN_RATIO,
        VAL_RATIO,
        MAX_IMAGES_PER_CLASS
    )

    print_split_summary(counts)

    # --------------------
    # Transforms
    # --------------------

    train_transform = get_train_transform(IMG_SIZE)

    val_transform = get_val_transform(IMG_SIZE)

    # --------------------
    # Loaders
    # --------------------
    (
        train_dataset,
        val_dataset,
        test_dataset,
        train_loader,
        val_loader,
        test_loader
    ) = create_dataloaders(
        BASE_DIR,
        SELECTED_CLASSES,
        train_transform,
        val_transform,
        BATCH_SIZE
    )

 #   show_batch(train_loader, "Train Batch")

    # --------------------
    # Model
    # --------------------

    model = build_resnet50(NUM_CLASSES)

    model = model.to(device)

    print_model_summary(model)

    optimizer = create_optimizer(model)

    scheduler = create_scheduler(optimizer, 20)

    criterion = create_loss()

    callbacks = [ModelCheckpoint("best_model.pt"), EarlyStopping(patience=5)]

    # --------------------
    # Train
    # --------------------

    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        device=device,
        epochs=20,
        callbacks=callbacks
    )

    plot_history(history)
    print("\nLoading best model for test...")
    model.load_state_dict(torch.load("best_model.pt"))
    model = model.to(device)
    # --------------------
    # Test
    # --------------------
    (images, preds, labels, test_acc) = evaluate_test_set(model, test_loader, device)

    class_names = SELECTED_CLASSES

    plot_confusion_matrix( labels, preds, class_names)

    show_samples(images, labels, preds, class_names, correct=True)

if __name__ == "__main__":
    main()
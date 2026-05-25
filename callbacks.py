import torch


class Callback:

    def on_train_start(self):
        pass

    def on_train_end(self):
        pass

    def on_epoch_start(self, epoch):
        pass

    def on_epoch_end(self, epoch, logs=None):
        pass


class ModelCheckpoint(Callback):

    def __init__(self, filepath):

        self.best_acc = 0.0
        self.filepath = filepath

    def on_epoch_end(self, epoch, logs=None):

        val_acc = logs["val_acc"]

        if val_acc > self.best_acc:

            self.best_acc = val_acc

            torch.save(
                logs["model"].state_dict(),
                self.filepath
            )

            print(
                f"New best model saved "
                f"(val_acc={val_acc:.4f})"
            )


class EarlyStopping(Callback):

    def __init__(self, patience=5):

        self.patience = patience

        self.best_acc = 0.0

        self.counter = 0

        self.early_stop = False

    def on_epoch_end(self, epoch, logs=None):

        val_acc = logs["val_acc"]

        if val_acc > self.best_acc:

            self.best_acc = val_acc
            self.counter = 0

        else:

            self.counter += 1

            print(
                f"EarlyStopping counter: "
                f"{self.counter}/{self.patience}"
            )

            if self.counter >= self.patience:

                print("Early stopping triggered")

                self.early_stop = True
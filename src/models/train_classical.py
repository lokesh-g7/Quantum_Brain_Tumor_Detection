import torch
import torch.optim as optim

from configs.config import (
    DEVICE,
    EPOCHS,
    LEARNING_RATE
)

from src.models.classical_model import build_classical_model
from src.models.trainer import Trainer
from src.models.losses import get_loss_function
from src.preprocessing.data_loader import (
    train_loader,
    val_loader
)


def main():

    model = build_classical_model()

    criterion = get_loss_function()

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=DEVICE
    )

    best_acc = 0

    for epoch in range(EPOCHS):

        print("=" * 60)
        print(f"Epoch {epoch+1}/{EPOCHS}")
        print("=" * 60)

        train_loss, train_metrics = trainer.train_one_epoch()

        val_loss, val_metrics = trainer.validate()

        print(f"Train Loss : {train_loss:.4f}")
        print(f"Val Loss   : {val_loss:.4f}")

        print(f"Train Acc  : {train_metrics['accuracy']:.4f}")
        print(f"Val Acc    : {val_metrics['accuracy']:.4f}")

        print(f"Train F1   : {train_metrics['f1']:.4f}")
        print(f"Val F1     : {val_metrics['f1']:.4f}")

        if val_metrics["accuracy"] > best_acc:

            best_acc = val_metrics["accuracy"]

            torch.save(
                model.state_dict(),
                "models/checkpoints/classical_model.pth"
            )

            print("\n✅ Classical Model Saved\n")


if __name__ == "__main__":
    main()
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from configs.config import (
    DEVICE,
    EPOCHS,
    LEARNING_RATE
)

from src.models.hybrid_model import HybridModel
from src.models.trainer import Trainer
from src.models.losses import get_loss_function
from src.preprocessing.data_loader import (
    train_loader,
    val_loader
)


def main():

    model = HybridModel().to(DEVICE)

    criterion = get_loss_function()

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    # Cosine Learning Rate Scheduler
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
        eta_min=1e-6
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
    patience = 5
    trigger = 0

    for epoch in range(EPOCHS):

        print("=" * 60)
        print(f"Epoch {epoch+1}/{EPOCHS}")
        print("=" * 60)

        train_loss, train_metrics = trainer.train_one_epoch()

        val_loss, val_metrics = trainer.validate()

        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Learning Rate : {current_lr:.8f}")
        print(f"Train Loss : {train_loss:.4f}")
        print(f"Val Loss   : {val_loss:.4f}")

        print(f"Train Acc  : {train_metrics['accuracy']:.4f}")
        print(f"Val Acc    : {val_metrics['accuracy']:.4f}")

        print(f"Train F1   : {train_metrics['f1']:.4f}")
        print(f"Val F1     : {val_metrics['f1']:.4f}")

        if val_metrics["accuracy"] > best_acc:

            best_acc = val_metrics["accuracy"]
            trigger = 0

            torch.save(
                model.state_dict(),
                "models/checkpoints/best_model.pth"
            )

            print("\n✅ Best Model Saved\n")

        else:

            trigger += 1

            print(f"EarlyStopping Counter : {trigger}/{patience}")

            if trigger >= patience:

                print("\n🛑 Early Stopping Triggered")
                break


if __name__ == "__main__":
    main()
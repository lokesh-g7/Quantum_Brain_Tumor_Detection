import torch
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler

from src.evaluation.metrics import calculate_metrics


class Trainer:

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        device,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device

        # Automatic Mixed Precision
        self.scaler = GradScaler(enabled=(device == "cuda"))

    def train_one_epoch(self):

        self.model.train()

        running_loss = 0

        y_true = []
        y_pred = []

        loop = tqdm(self.train_loader)

        for images, labels in loop:

            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=(self.device == "cuda")):

                outputs = self.model(images)

                loss = self.criterion(outputs, labels)

            self.scaler.scale(loss).backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=1.0
            )

            self.scaler.step(self.optimizer)

            self.scaler.update()

            running_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

            loop.set_postfix(loss=loss.item())

        metrics = calculate_metrics(y_true, y_pred)

        return running_loss / len(self.train_loader), metrics

    def validate(self):

        self.model.eval()

        running_loss = 0

        y_true = []
        y_pred = []

        with torch.no_grad():

            for images, labels in self.val_loader:

                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                with autocast(enabled=(self.device == "cuda")):

                    outputs = self.model(images)

                    loss = self.criterion(outputs, labels)

                running_loss += loss.item()

                preds = torch.argmax(outputs, dim=1)

                y_true.extend(labels.cpu().numpy())
                y_pred.extend(preds.cpu().numpy())

        metrics = calculate_metrics(y_true, y_pred)

        return running_loss / len(self.val_loader), metrics
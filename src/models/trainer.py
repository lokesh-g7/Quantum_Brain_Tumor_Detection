import torch
from tqdm import tqdm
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

    def train_one_epoch(self):

        self.model.train()

        running_loss = 0

        y_true = []
        y_pred = []

        loop = tqdm(self.train_loader)

        for images, labels in loop:

            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()

            outputs = self.model(images)

            loss = self.criterion(outputs, labels)

            loss.backward()

# Gradient Clipping
            torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            max_norm=1.0
)

            self.optimizer.step()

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

                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)

                loss = self.criterion(outputs, labels)

                running_loss += loss.item()

                preds = torch.argmax(outputs, dim=1)

                y_true.extend(labels.cpu().numpy())
                y_pred.extend(preds.cpu().numpy())

        metrics = calculate_metrics(y_true, y_pred)

        return running_loss / len(self.val_loader), metrics
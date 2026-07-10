import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from configs.config import DEVICE, NUM_CLASSES
from src.models.hybrid_model import HybridModel
from src.preprocessing.data_loader import val_loader


def evaluate():

    model = HybridModel().to(DEVICE)

    model.load_state_dict(
        torch.load(
            "models/checkpoints/best_model.pth",
            map_location=DEVICE
        )
    )

    model.eval()

    y_true = []
    y_pred = []
    y_prob = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)

            outputs = model(images)

            probs = torch.softmax(outputs, dim=1)

            preds = torch.argmax(outputs, dim=1)

            y_true.extend(labels.numpy())

            y_pred.extend(preds.cpu().numpy())

            y_prob.extend(probs.cpu().numpy())

    print("=" * 60)
    print("Classification Report")
    print("=" * 60)
    print(classification_report(y_true, y_pred))

    print("=" * 60)
    print("Confusion Matrix")
    print("=" * 60)
    print(confusion_matrix(y_true, y_pred))

    y_true_bin = label_binarize(
        y_true,
        classes=list(range(NUM_CLASSES))
    )

    auc = roc_auc_score(
        y_true_bin,
        y_prob,
        multi_class="ovr"
    )

    print("=" * 60)
    print(f"AUC : {auc:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    evaluate()
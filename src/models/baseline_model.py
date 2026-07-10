import timm
import torch
import torch.nn as nn

from configs.config import MODEL_NAME, NUM_CLASSES, DEVICE


def build_model():

    model = timm.create_model(
        MODEL_NAME,
        pretrained=True
    )

    # Replace classifier
    if hasattr(model, "classifier"):
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, NUM_CLASSES)

    elif hasattr(model, "fc"):
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, NUM_CLASSES)

    device = torch.device(DEVICE)
    model = model.to(device)

    return model


if __name__ == "__main__":

    model = build_model()

    print("=" * 60)
    print("MODEL LOADED SUCCESSFULLY")
    print("=" * 60)
    print(f"Model : {MODEL_NAME}")
    print(f"Device: {DEVICE}")

    x = torch.randn(1, 3, 224, 224).to(torch.device(DEVICE))

    y = model(x)

    print("Output Shape:", y.shape)
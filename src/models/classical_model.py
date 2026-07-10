import timm
import torch
import torch.nn as nn
from configs.config import MODEL_NAME, NUM_CLASSES, DEVICE


def build_classical_model():

    model = timm.create_model(
        MODEL_NAME,
        pretrained=True,
        num_classes=NUM_CLASSES
    )

    return model.to(DEVICE)
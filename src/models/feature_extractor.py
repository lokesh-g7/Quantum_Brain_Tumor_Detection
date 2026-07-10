import timm
import torch.nn as nn

from configs.config import MODEL_NAME


class FeatureExtractor(nn.Module):

    def __init__(self):
        super().__init__()

        self.model = timm.create_model(
            MODEL_NAME,
            pretrained=True,
            num_classes=0  # Remove classifier
        )

    def forward(self, x):
        return self.model(x)
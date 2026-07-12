import timm
import torch.nn as nn

from configs.config import MODEL_NAME
from src.models.cbam import CBAM


class FeatureExtractor(nn.Module):

    def __init__(self):
        super().__init__()

        self.backbone = timm.create_model(
            MODEL_NAME,
            pretrained=True,
            num_classes=0
        )

        # EfficientNet-B0 outputs 1280 features
        self.cbam = CBAM(1280)

    def forward(self, x):

        features = self.backbone(x)

        features = self.cbam(features)

        return features
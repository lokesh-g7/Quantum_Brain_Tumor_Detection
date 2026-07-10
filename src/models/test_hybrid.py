import torch

from src.models.hybrid_model import HybridModel

model = HybridModel()

x = torch.randn(2, 3, 224, 224)

y = model(x)

print("Output Shape:", y.shape)
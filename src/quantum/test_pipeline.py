import torch

from src.models.feature_extractor import FeatureExtractor
from src.quantum.quantum_pipeline import QuantumPipeline

x = torch.randn(1, 3, 224, 224)

extractor = FeatureExtractor()

with torch.no_grad():
    features = extractor(x).squeeze().numpy()

pipeline = QuantumPipeline()

result = pipeline.run(features)

print("Selected Indices :", result["indices"])
print("Selected Features:", result["selected_features"])
print("Angles :", result["angles"])
print("Statevector :", result["statevector"])
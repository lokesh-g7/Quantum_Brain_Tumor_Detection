import torch
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.models.feature_extractor import FeatureExtractor
from src.quantum.encoder import QuantumEncoder
from src.quantum.circuit import QuantumCircuitSimulator

# Dummy MRI image
x = torch.randn(1, 3, 224, 224)

# EfficientNet Feature Extractor
extractor = FeatureExtractor()

with torch.no_grad():
    features = extractor(x)

features = features.squeeze().numpy()

print("Feature Shape:", features.shape)

# Take first 4 features
features = features[:4]

print("Selected Features:", features)

# Quantum Encoding
encoder = QuantumEncoder()
angles = encoder.encode(features)

print("Angles:", angles)

# Quantum Circuit
sim = QuantumCircuitSimulator()

counts, circuit = sim.run(angles)

print("Counts:", counts)

print(circuit.draw())
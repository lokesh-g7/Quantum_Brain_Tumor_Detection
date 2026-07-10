import torch
import torch.nn as nn

from src.models.feature_extractor import FeatureExtractor
from src.quantum.quantum_pipeline import QuantumPipeline


class HybridModel(nn.Module):

    def __init__(self, num_classes=4):

        super().__init__()

        self.extractor = FeatureExtractor()

        # Reduce classical features for quantum circuit
        self.quantum_reducer = nn.Linear(
            1280,
            16
        )

        self.quantum = QuantumPipeline()


        self.classifier = nn.Sequential(

            nn.Linear(
                1280 + 16,
                512
            ),

            nn.ReLU(),

            nn.Dropout(0.4),


            nn.Linear(
                512,
                256
            ),

            nn.ReLU(),


            nn.Linear(
                256,
                num_classes
            )
        )


    def forward(self,x):


        # Allow CNN learning
        features = self.extractor(x)


        # Quantum input
        quantum_input = self.quantum_reducer(features)


        quantum_features=[]


        for feature in quantum_input:

            result = self.quantum.run(
                feature.detach().cpu().numpy()
            )

            quantum_features.append(
                result["statevector"]
            )


        quantum_features=torch.tensor(
            quantum_features,
            dtype=torch.float32,
            device=x.device
        )


        fused=torch.cat(
            [
                features,
                quantum_features
            ],
            dim=1
        )


        output=self.classifier(fused)


        return output
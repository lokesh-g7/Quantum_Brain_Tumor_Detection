import torch
import torch.nn as nn
import numpy as np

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

        self.feature_attention = nn.Sequential(

        nn.Linear(
            1280 + 16,
            1280 + 16
        ),

        nn.ReLU(),

        nn.Sigmoid()

    )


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



        quantum_features = torch.from_numpy(
            np.array(quantum_features, dtype=np.float32)
        ).to(x.device)

        fused = torch.cat(
            [
                features,
                quantum_features
            ],
            dim=1
        )

        attention = self.feature_attention(fused)

        fused = fused * attention


        output=self.classifier(fused)


        return output
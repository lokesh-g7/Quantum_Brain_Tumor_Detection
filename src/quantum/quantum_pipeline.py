from src.quantum.feature_selector import QuantumFeatureSelector
from src.quantum.encoder import QuantumEncoder
from src.quantum.circuit import QuantumCircuitSimulator


class QuantumPipeline:

    def __init__(self):
        self.selector = QuantumFeatureSelector(n_features=4)
        self.encoder = QuantumEncoder()
        self.simulator = QuantumCircuitSimulator()

    def run(self, features):

        selected_features, indices = self.selector.select(features)

        angles = self.encoder.encode(selected_features)

        statevector, circuit = self.simulator.run(angles)
        return {
            "selected_features": selected_features,
            "indices": indices,
            "angles": angles,
            "statevector": statevector,        
            "circuit": circuit
        }
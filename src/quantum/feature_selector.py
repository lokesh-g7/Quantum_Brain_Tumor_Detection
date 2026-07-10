import numpy as np


class QuantumFeatureSelector:

    def __init__(self, n_features=4):
        self.n_features = n_features

    def select(self, features):
        features = np.asarray(features)
        idx = np.argsort(np.abs(features))[-self.n_features:]
        return features[idx], idx
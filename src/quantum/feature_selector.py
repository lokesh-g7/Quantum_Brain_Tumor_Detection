import numpy as np


class QuantumFeatureSelector:

    def __init__(self, n_features=4):
        self.n_features = n_features

    def normalize(self, features):

        features = np.asarray(features, dtype=np.float32)

        mean = np.mean(features)

        std = np.std(features)

        if std < 1e-8:
            std = 1e-8

        return (features - mean) / std

    def select(self, features):

        features = self.normalize(features)

        score = np.abs(features)

        idx = np.argsort(score)[-self.n_features:]

        selected = features[idx]

        return selected, idx
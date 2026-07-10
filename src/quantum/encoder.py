import numpy as np


class QuantumEncoder:
    """
    Converts classical deep features into
    quantum rotation angles.
    """

    def __init__(self):
        pass

    def encode(self, features):
        """
        Normalize features and convert to angles.
        """

        features = np.asarray(features, dtype=np.float32)

        # Normalize to [0,1]
        features = (features - features.min()) / (
            features.max() - features.min() + 1e-8
        )

        # Convert to radians
        angles = features * np.pi

        return angles
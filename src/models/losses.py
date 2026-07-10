import torch.nn as nn

def get_loss_function():
    """
    Medical image classification loss.
    Uses label smoothing to reduce overconfidence.
    """
    return nn.CrossEntropyLoss(label_smoothing=0.1)
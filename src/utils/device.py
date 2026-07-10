import torch

def get_device():
    if torch.cuda.is_available():
        print("Using GPU")
        return torch.device("cuda")

    print("Using CPU")
    return torch.device("cpu")
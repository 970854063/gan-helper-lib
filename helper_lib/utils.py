import os
import random
import torch
import numpy as np

def set_seed(seed: int = 42):
    """
    Set global random seeds for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_device():
    """
    Return 'cuda' if available, else 'cpu'.
    """
    return "cuda" if torch.cuda.is_available() else "cpu"

def save_model(model, path: str):
    """
    Save model state_dict to the given path. Creates parent dirs if needed.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)

def load_model(model, path: str, map_location=None):
    """
    Load model state_dict from path into the provided model instance.
    """
    state = torch.load(path, map_location=map_location)
    model.load_state_dict(state)
    return model

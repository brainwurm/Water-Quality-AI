import os
import random

import numpy as np
import yaml

# torch is imported lazily by the two functions below that actually need it.
# Serving runs the ONNX graph and never touches them, and engine.py's numpy
# preprocessing exists precisely to keep torch out of the deployment image --
# an eager import here would have put it back in.


def load_config(path='configs/default.yaml'):
    with open(path) as fh:
        return yaml.safe_load(fh)


def set_seed(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(prefer=None):
    """Pick the best available device.

    Apple silicon exposes MPS rather than CUDA, so checking only for CUDA -- as
    the original training script did -- silently falls back to CPU here.
    """
    import torch

    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path

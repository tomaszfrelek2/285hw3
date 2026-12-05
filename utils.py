import json
import random

import numpy as np
import torch


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_amp_dtype(device):
    # Mixed precision: bf16 on Ampere or newer, fp16 otherwise.
    # Older GPUs like the T4 only emulate bf16, which is very slow.
    if device.type != "cuda":
        return None
    major, _ = torch.cuda.get_device_capability()
    return torch.bfloat16 if major >= 8 else torch.float16


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=str)

"""Deterministic seeding for a CPU training run."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, num_threads: int = 4) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    threads = max(1, min(num_threads, os.cpu_count() or 1))
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # Interop threads cannot be changed once PyTorch has parallelized.
        pass

"""Seeding of every random number generator used by the project (EXECUTION_PLAN §4.8)."""

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python's ``random``, NumPy's global generator and torch on every device.

    ``torch.manual_seed`` seeds the CPU generator and the CUDA and MPS generators. Small
    numerical differences between devices remain expected (§4.8): seeds measure training
    variance on one device, not bit-exact reproducibility across machines.

    Args:
        seed: Seed value (the run's seed, for example 1, 2 or 3).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

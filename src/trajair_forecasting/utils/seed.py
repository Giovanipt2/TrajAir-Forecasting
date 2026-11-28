"""Seeding, capture and restore of every random number generator (EXECUTION_PLAN §4.5, §4.8).

:func:`set_seed` seeds Python's ``random``, NumPy's global generator and torch.
:func:`capture_rng_state` and :func:`restore_rng_state` save and restore all of them in
``last.pt``, so that a resumed training draws exactly the same batches and dropout masks
as an uninterrupted one. The captured state only contains plain Python values and tensors,
so checkpoints load with ``torch.load(..., weights_only=True)``.
"""

import random
from typing import Any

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


def capture_rng_state() -> dict[str, Any]:
    """Capture the state of every random number generator.

    Returns:
        A mapping with the ``python``, ``numpy`` and ``torch`` states, plus ``cuda`` and
        ``mps`` when those devices are available. NumPy's key array is stored as a list of
        integers so the state contains no NumPy objects.
    """
    algorithm, key, pos, has_gauss, gauss = np.random.get_state()
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": {
            "algorithm": algorithm,
            "key": key.tolist(),
            "pos": int(pos),
            "has_gauss": int(has_gauss),
            "gauss": float(gauss),
        },
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore generator states captured by :func:`capture_rng_state`.

    Device states (``cuda``, ``mps``) are restored only when the device is available, so a
    checkpoint taken on one machine can still be resumed on another (without bit-exactness).

    Args:
        state: A mapping returned by :func:`capture_rng_state` (possibly after a round trip
            through ``torch.save`` / ``torch.load``).
    """
    version, internal, gauss = state["python"]
    random.setstate((version, tuple(internal), gauss))
    numpy_state = state["numpy"]
    np.random.set_state(
        (
            numpy_state["algorithm"],
            np.asarray(numpy_state["key"], dtype=np.uint32),
            numpy_state["pos"],
            numpy_state["has_gauss"],
            numpy_state["gauss"],
        )
    )
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    if "mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"].cpu())

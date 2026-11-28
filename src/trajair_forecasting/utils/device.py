"""Device selection (EXECUTION_PLAN §4.8, step 0.4).

Code never hard-codes a device: it asks :func:`get_device`, which with ``"auto"`` picks
CUDA, then Apple's MPS, then the CPU.
"""

import torch

DEVICE_PREFERENCES: tuple[str, ...] = ("auto", "cuda", "mps", "cpu")
"""Accepted values of the ``--device`` option."""


def get_device(pref: str = "auto") -> torch.device:
    """Return the torch device to use.

    Args:
        pref: ``"auto"`` (CUDA, then MPS, then CPU) or an explicit ``"cuda"``, ``"mps"``
            or ``"cpu"``.

    Returns:
        The selected device.

    Raises:
        ValueError: If ``pref`` is not one of ``DEVICE_PREFERENCES``.
        RuntimeError: If an explicitly requested accelerator is not available.
    """
    if pref not in DEVICE_PREFERENCES:
        raise ValueError(f"device must be one of {list(DEVICE_PREFERENCES)}, got '{pref}'")
    cuda_available = torch.cuda.is_available()
    mps_available = torch.backends.mps.is_available()
    if pref == "auto":
        if cuda_available:
            return torch.device("cuda")
        if mps_available:
            return torch.device("mps")
        return torch.device("cpu")
    if (pref == "cuda" and not cuda_available) or (pref == "mps" and not mps_available):
        raise RuntimeError(f"device '{pref}' was requested but is not available on this machine")
    return torch.device(pref)

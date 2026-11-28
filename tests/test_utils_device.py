"""Tests of device selection, seeding and the MPS fallback setting (EXECUTION_PLAN step 0.4)."""

import os
import random

import numpy as np
import pytest
import torch

import trajair_forecasting
from trajair_forecasting.utils.device import get_device
from trajair_forecasting.utils.seed import set_seed


def fake_accelerators(monkeypatch: pytest.MonkeyPatch, cuda: bool, mps: bool) -> None:
    """Pretend that CUDA and MPS are (or are not) available.

    Args:
        monkeypatch: Pytest fixture used to patch torch's availability checks.
        cuda: Whether CUDA should look available.
        mps: Whether MPS should look available.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)


def test_get_device_cpu_returns_cpu() -> None:
    """Asking for the CPU always gives the CPU."""
    assert get_device("cpu") == torch.device("cpu")


def test_get_device_rejects_unknown_preference() -> None:
    """A misspelt device name raises."""
    with pytest.raises(ValueError, match="device must be one of"):
        get_device("gpu")


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_auto_prefers_cuda_then_mps_then_cpu(
    monkeypatch: pytest.MonkeyPatch, cuda: bool, mps: bool, expected: str
) -> None:
    """``auto`` picks CUDA, then MPS, then the CPU."""
    fake_accelerators(monkeypatch, cuda=cuda, mps=mps)

    assert get_device("auto").type == expected


@pytest.mark.parametrize("pref", ["cuda", "mps"])
def test_explicit_unavailable_accelerator_raises(
    monkeypatch: pytest.MonkeyPatch, pref: str
) -> None:
    """Explicitly asking for a missing accelerator raises instead of silently using the CPU."""
    fake_accelerators(monkeypatch, cuda=False, mps=False)

    with pytest.raises(RuntimeError, match="not available"):
        get_device(pref)


def draw_numbers() -> tuple[float, float, list[float]]:
    """Draw one number from each seeded generator.

    Returns:
        A Python, a NumPy and a torch random draw.
    """
    return random.random(), float(np.random.rand()), torch.rand(3).tolist()


def test_set_seed_makes_every_generator_reproducible() -> None:
    """The same seed gives the same draws in Python, NumPy and torch; another seed differs."""
    set_seed(1)
    first = draw_numbers()
    set_seed(1)
    again = draw_numbers()
    set_seed(2)
    other = draw_numbers()

    assert first == again
    assert all(a != b for a, b in zip(first, other, strict=True))


def test_package_enables_the_mps_fallback() -> None:
    """Importing the package sets PYTORCH_ENABLE_MPS_FALLBACK (EXECUTION_PLAN §4.8)."""
    assert trajair_forecasting is not None
    assert "PYTORCH_ENABLE_MPS_FALLBACK" in os.environ

"""Tests of the model zoo: MLP, GRU and Transformer (EXECUTION_PLAN step 2.2).

Every network is built from its real ``configs/models/<name>.yaml`` through the model
registry, as ``trajair train`` does.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from trajair_forecasting.config import SchedulerConfig, TrainConfig, load_run_config
from trajair_forecasting.data.windows import WindowSet
from trajair_forecasting.models import build_model
from trajair_forecasting.models.base import ModelContext
from trajair_forecasting.models.network import NetworkForecaster
from trajair_forecasting.models.transformer import TransformerModule
from trajair_forecasting.training.trainer import fit_network

REPO_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
"""The repository's real configuration folder."""

NETWORKS = ("mlp", "gru", "transformer")
"""Registered network names."""

F, OBS, T = 8, 11, 12
"""Input features, observed steps and predicted points of the main protocol."""


def context(obs_len: int = OBS) -> ModelContext:
    """Build a model context of the main protocol with unit scaling.

    Args:
        obs_len: Observed steps.

    Returns:
        The context.
    """
    names = ["dx", "dy", "dz", "x", "y", "z", "wind_x", "wind_y"]
    return ModelContext(names, np.zeros(F, np.float32), np.ones(F, np.float32), T, 10, obs_len)


def yaml_params(name: str) -> dict[str, Any]:
    """Return the hyperparameters of a network from its real YAML file.

    Args:
        name: Network name.

    Returns:
        The ``params`` of ``configs/models/<name>.yaml``.
    """
    return dict(load_run_config("main", name, 1, REPO_CONFIG_DIR).model.params)


def network(name: str, obs_len: int = OBS) -> NetworkForecaster:
    """Build a registered network from its YAML, on the CPU.

    Args:
        name: Network name.
        obs_len: Observed steps.

    Returns:
        The model.
    """
    torch.manual_seed(0)
    model = build_model(name, yaml_params(name), context(obs_len))
    model.device = torch.device("cpu")
    return model


@pytest.mark.parametrize("name", NETWORKS)
def test_networks_build_from_their_yaml_and_predict_offsets(name: str) -> None:
    """Each network instantiates from its YAML and predicts (N, 12, 3) float32 offsets."""
    model = network(name)
    X = np.random.default_rng(0).normal(size=(5, OBS, F)).astype(np.float32)

    offsets = model.predict(X)

    assert isinstance(model, NetworkForecaster) and model.family == "deep"
    assert offsets.shape == (5, T, 3) and offsets.dtype == np.float32
    assert model.module(torch.from_numpy(X)).shape in {(5, T, 3), (5, 3 * T)}


@pytest.mark.parametrize("name", NETWORKS)
def test_parameter_count_is_reported(name: str) -> None:
    """n_params counts every trainable parameter of the module."""
    model = network(name)

    assert model.n_params() == sum(p.numel() for p in model.module.parameters()) > 0


def expected_flops(name: str) -> int:
    """Count by hand the matrix-product FLOPs of one prediction (2 per multiply-add).

    Args:
        name: Network name (YAML hyperparameters).

    Returns:
        The FLOPs PyTorch's counter should report.
    """
    p = yaml_params(name)
    out = 3 * T
    if name == "mlp":
        h, layers = p["hidden_size"], p["num_layers"]
        return 2 * (OBS * F * h + (layers - 1) * h * h + h * out)
    if name == "gru":
        h, layers = p["hidden_size"], p["num_layers"]
        projection = 2 * OBS * F * h
        recurrence = OBS * layers * 2 * 3 * h * (h + h)  # 3 gates, input and hidden products
        head = 2 * (h * h + h * out)
        return projection + recurrence + head
    d, layers, f = p["d_model"], p["num_layers"], p["ff_mult"] * p["d_model"]
    s = OBS + 1  # [CLS] + observed steps
    projection = 2 * OBS * F * d
    per_layer = 2 * s * d * 3 * d + 2 * 2 * s * s * d + 2 * s * d * d + 2 * 2 * s * d * f
    head = 2 * (d * d + d * out)
    return projection + layers * per_layer + head


@pytest.mark.parametrize("name", NETWORKS)
def test_flops_match_a_hand_count(name: str) -> None:
    """FlopCounterMode measures exactly the hand count for all three networks."""
    flops, method = network(name).flops_per_sample()

    assert method == "flop_counter"
    assert flops == expected_flops(name)


def test_transformer_uses_the_order_of_the_steps() -> None:
    """Shuffling the observed steps changes the output: the position embedding is used."""
    model = network("transformer").module.eval()
    x = torch.randn(4, OBS, F, generator=torch.Generator().manual_seed(1))
    shuffled = x[:, torch.randperm(OBS, generator=torch.Generator().manual_seed(2))]

    with torch.no_grad():
        assert not torch.allclose(model(x), model(shuffled), atol=1e-4)


def test_transformer_rejects_heads_that_do_not_divide_the_width() -> None:
    """num_heads must divide d_model."""
    with pytest.raises(ValueError, match="divide"):
        TransformerModule(F, OBS, T, d_model=64, num_heads=3, num_layers=1, ff_mult=2, dropout=0.0)


@pytest.mark.parametrize("name", NETWORKS)
def test_networks_accept_a_longer_history(name: str) -> None:
    """With obs_len = 30 (history-length ablation) the networks still predict 12 points."""
    model = network(name, obs_len=30)

    assert model.predict(np.zeros((2, 30, F), np.float32)).shape == (2, T, 3)


def random_windows(n: int) -> WindowSet:
    """Build random windows whose offsets depend on the inputs (learnable).

    Args:
        n: Number of windows.

    Returns:
        The windows.
    """
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, OBS, F)).astype(np.float32)
    Y = np.repeat(X[:, -1:, :3], T, axis=1) * np.arange(1, T + 1)[None, :, None]
    meta = pd.DataFrame({"window_id": [f"w{i}" for i in range(n)]})
    return WindowSet(
        X=X,
        Y=Y.astype(np.float32),
        p_last=np.zeros((n, 3), np.float32),
        P_true=Y.astype(np.float32),
        meta=meta,
    )


@pytest.mark.parametrize("name", NETWORKS)
def test_networks_learn_through_the_trainer(name: str) -> None:
    """A few epochs of the real trainer reduce the validation error of every network."""
    windows = random_windows(256)
    rows = []
    config = TrainConfig(
        optimizer="adamw",
        lr=3e-3,
        weight_decay=0.0,
        batch_size=64,
        max_epochs=40,
        patience=40,
        grad_clip=1.0,
        scheduler=SchedulerConfig(warmup_epochs=1, plateau_factor=0.5, plateau_patience=5),
    )

    fit_network(
        network(name).module,
        windows,
        windows,
        config,
        x_mean=np.zeros(F, np.float32),
        x_std=np.ones(F, np.float32),
        device=torch.device("cpu"),
        epoch_callback=lambda epoch, row: rows.append(row["val_ade"]),
    )

    assert rows[-1] < 0.7 * rows[0]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS device")
@pytest.mark.parametrize("name", NETWORKS)
def test_forward_on_mps(name: str) -> None:
    """The forward pass works on Apple's MPS device and agrees with the CPU."""
    model = network(name)
    X = np.random.default_rng(0).normal(size=(3, OBS, F)).astype(np.float32)
    on_cpu = model.predict(X)

    model.device = torch.device("mps")
    on_mps = model.predict(X)

    np.testing.assert_allclose(on_mps, on_cpu, atol=1e-4)

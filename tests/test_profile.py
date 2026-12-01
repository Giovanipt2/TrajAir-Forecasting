"""Tests of the inference-cost profiling (EXECUTION_PLAN step 3.2)."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from test_classical import context, make_window_set
from test_classical import workdir as workdir  # noqa: F401  (the synthetic-week fixture)

from trajair_forecasting import cli
from trajair_forecasting.evaluation import profile
from trajair_forecasting.evaluation.profile import (
    measure_latencies,
    median_latency_ms,
    profile_devices,
)
from trajair_forecasting.models.classical import KNN, LightGBM, Ridge
from trajair_forecasting.models.physics import ConstantVelocity


class _FakeModel:
    """Minimal model: records the device and batch size of each prediction."""

    def __init__(self, family: str) -> None:
        """Create a fake model of the given family."""
        self.family = family
        self.device = torch.device("cpu")
        self.calls: list[tuple[str, int]] = []

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Record the call and return zero offsets."""
        self.calls.append((self.device.type, len(X)))
        return np.zeros((len(X), 12, 3), np.float32)


def test_median_latency_makes_warmup_then_timed_calls() -> None:
    """Warm-up calls come first, then the timed calls; the median is non-negative."""
    calls = []
    ms = median_latency_ms(lambda X: calls.append(len(X)), np.zeros((4, 11, 8)), calls=5, warmup=3)

    assert len(calls) == 8 and ms >= 0
    with pytest.raises(ValueError, match="at least one"):
        median_latency_ms(lambda X: None, np.zeros((1, 11, 8)), calls=0)


def test_networks_are_profiled_on_cpu_and_accelerator_others_on_cpu() -> None:
    """The accelerator is added for networks only, and only when it is not the CPU."""
    mps = torch.device("mps")
    assert [d.type for d in profile_devices(_FakeModel("deep"), mps)] == ["cpu", "mps"]
    assert [d.type for d in profile_devices(_FakeModel("deep"), torch.device("cpu"))] == ["cpu"]
    assert [d.type for d in profile_devices(_FakeModel("classical"), mps)] == ["cpu"]


def test_latencies_per_device_and_batch() -> None:
    """Each device and batch size is timed; per-window values for batches above one."""
    model = _FakeModel("deep")
    devices = [torch.device("cpu"), torch.device("meta")]

    result = measure_latencies(model, np.zeros((8, 11, 8)), devices, {1: 2, 8: 2}, warmup=1)

    assert set(result) == {"cpu", "meta"}
    assert set(result["cpu"]) == {"batch_1_ms", "batch_8_ms", "per_sample_8_ms"}
    assert {(d, b) for d, b in model.calls} == {("cpu", 1), ("cpu", 8), ("meta", 1), ("meta", 8)}
    assert len(model.calls) == 2 * 2 * (1 + 2)
    with pytest.raises(ValueError, match="needs 8 windows"):
        measure_latencies(model, np.zeros((4, 11, 8)), devices, {1: 2, 8: 2})


def test_flops_are_analytical_for_physics_and_ridge_and_absent_for_knn_and_lightgbm() -> None:
    """Constant velocity 3k + 3T; Ridge 2 x inputs x outputs; k-NN and LightGBM by latency."""
    ctx = context()
    assert ConstantVelocity({"k": 3}, ctx).flops_per_sample() == (45, "analytical")

    rng = np.random.default_rng(0)
    windows = make_window_set(rng.normal(size=(50, 11, 8)), rng.normal(size=(50, 12, 3)))
    ridge = Ridge({"alpha": 1.0}, ctx)
    assert ridge.flops_per_sample() == (None, "unavailable")
    ridge.fit(windows, windows)
    assert ridge.flops_per_sample() == (2 * 68 * 36, "analytical")

    lgb_params = {
        "num_leaves": 7,
        "learning_rate": 0.1,
        "min_child_samples": 5,
        "feature_fraction": 0.9,
        "lambda_l2": 1.0,
    }
    assert KNN({"n_neighbors": 3, "weights": "uniform"}, ctx).flops_per_sample() == (
        None,
        "not_applicable",
    )
    assert LightGBM(lgb_params, ctx).flops_per_sample() == (None, "not_applicable")


def test_cli_profile_writes_meta_skips_and_forces(
    workdir: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Profiling fills meta.json; a second call skips; --force measures again; dry-run is inert."""
    monkeypatch.setattr(profile, "TIMED_CALLS", {1: 3, 4: 2})
    monkeypatch.setattr(profile, "WARMUP_CALLS", 1)
    assert (
        cli.main(["train", "--experiment", "main", "--models", "ridge", "constant_velocity"]) == 0
    )
    capsys.readouterr()

    argv = ["profile", "--experiment", "main", "--models", "ridge", "constant_velocity"]
    assert cli.main([*argv, "--dry-run"]) == 0
    assert capsys.readouterr().out.count("on cpu") == 2
    meta_path = workdir / "runs" / "main" / "ridge" / "seed_1" / "meta.json"
    assert json.loads(meta_path.read_text())["profile"] is None

    assert cli.main(argv) == 0
    assert capsys.readouterr().out.count("profiled") == 2
    meta = json.loads(meta_path.read_text())
    assert set(meta["profile"]["latency_ms"]) == {"cpu"}
    assert set(meta["profile"]["latency_ms"]["cpu"]) == {
        "batch_1_ms",
        "batch_4_ms",
        "per_sample_4_ms",
    }
    assert meta["profile"]["statistic"] == "median"
    assert meta["flops_method"] == "analytical" and meta["flops_per_sample"] % 72 == 0
    cv_meta = json.loads(
        meta_path.parents[1]
        .with_name("constant_velocity")
        .joinpath("seed_1", "meta.json")
        .read_text()
    )
    assert cv_meta["flops_per_sample"] == 45

    assert cli.main(argv) == 0
    assert capsys.readouterr().out.count("already profiled") == 2
    assert cli.main([*argv, "--force"]) == 0
    assert capsys.readouterr().out.count("profiled  ") == 2

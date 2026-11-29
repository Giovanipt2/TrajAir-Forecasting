"""Tests of the model interface, constant velocity and the evaluation path (EXECUTION_PLAN 1.4).

The end-to-end test runs ``tune → train → evaluate`` through the command line on the
synthetic week of ``tests/synthetic.py``, in a temporary working directory.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from synthetic import write_synthetic_week

from trajair_forecasting import cli
from trajair_forecasting.data import splits
from trajair_forecasting.data.windows import WindowSet
from trajair_forecasting.evaluation.evaluate import compute_metrics
from trajair_forecasting.evaluation.metrics import ade, ade_by_horizon
from trajair_forecasting.models import build_model
from trajair_forecasting.models.base import ModelContext
from trajair_forecasting.models.physics import ConstantVelocity
from trajair_forecasting.registry.run import load_run

REPO_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
"""The repository's real configuration folder."""

FEATURES = ["dx", "dy", "dz", "x", "y", "z", "wind_x", "wind_y"]
"""Input features of the main protocol."""


def context(features: list[str] = FEATURES) -> ModelContext:
    """Build a model context with unit scaling.

    Args:
        features: Input feature names.

    Returns:
        A context with mean 0, std 1, 12 points every 10 s.
    """
    n = len(features)
    return ModelContext(features, np.zeros(n, np.float32), np.ones(n, np.float32), 12, 10, 11)


def windows_with_velocity(velocities: np.ndarray) -> np.ndarray:
    """Build raw input windows whose displacement at each step is given.

    Args:
        velocities: Displacements ``(N, 11, 3)`` in km per second.

    Returns:
        Inputs ``(N, 11, 8)`` with those displacements and zeros elsewhere.
    """
    X = np.zeros((velocities.shape[0], 11, 8), np.float32)
    X[..., :3] = velocities
    return X


def test_constant_velocity_extrapolates_the_last_displacement() -> None:
    """With k = 1, offset j = 10 j × last displacement."""
    v = np.zeros((2, 11, 3))
    v[0, -1] = [0.04, 0.0, 0.001]
    v[1, -1] = [-0.03, 0.02, 0.0]
    model = ConstantVelocity({"k": 1}, context())

    offsets = model.predict(windows_with_velocity(v))

    assert offsets.shape == (2, 12, 3) and offsets.dtype == np.float32
    np.testing.assert_allclose(offsets[0, 0], [0.4, 0.0, 0.01], atol=1e-6)
    np.testing.assert_allclose(offsets[1, -1], [-3.6, 2.4, 0.0], atol=1e-5)


def test_constant_velocity_averages_the_last_k_displacements() -> None:
    """With k = 3, the velocity is the mean of the last three displacements."""
    v = np.zeros((1, 11, 3))
    v[0, -3:, 0] = [0.03, 0.04, 0.05]

    offsets = ConstantVelocity({"k": 3}, context()).predict(windows_with_velocity(v))

    np.testing.assert_allclose(offsets[0, :, 0], 0.04 * 10 * np.arange(1, 13), atol=1e-5)


@pytest.mark.parametrize("k", [0, -1, 2.5, "3", True])
def test_invalid_k_raises(k: object) -> None:
    """K must be a positive integer."""
    with pytest.raises(ValueError, match="positive integer"):
        ConstantVelocity({"k": k}, context())


def test_constant_velocity_needs_displacement_features() -> None:
    """Without dx, dy, dz in the inputs the model cannot be built."""
    with pytest.raises(ValueError, match="not available"):
        ConstantVelocity({"k": 1}, context(["x", "y", "z", "wind_x", "wind_y"]))


def test_constant_velocity_save_and_load(tmp_path: Path) -> None:
    """The chosen k survives a save / load round trip."""
    ConstantVelocity({"k": 5}, context()).save(tmp_path)
    restored = ConstantVelocity({"k": 1}, context())

    restored.load(tmp_path)

    assert restored.k == 5
    assert json.loads((tmp_path / "model.json").read_text()) == {"k": 5}


def test_build_model_knows_registered_models_only() -> None:
    """The registry builds constant velocity and rejects unknown names."""
    assert isinstance(build_model("constant_velocity", {"k": 2}, context()), ConstantVelocity)
    with pytest.raises(KeyError, match="not implemented yet"):
        build_model("lstm", {}, context())


def test_context_standardises_inputs_with_training_statistics() -> None:
    """Standardise applies (X - mean) / std per feature."""
    ctx = ModelContext(
        ["a", "b"], np.array([1.0, -2.0], np.float32), np.array([2.0, 4.0], np.float32), 12, 10, 11
    )
    X = np.array([[[3.0, 2.0]]], np.float32)

    np.testing.assert_allclose(ctx.standardise(X), [[[1.0, 1.0]]])


def test_metrics_follow_the_schema_and_the_metric_functions() -> None:
    """metrics.json has the §4.4 keys and its numbers come from evaluation/metrics.py."""
    rng = np.random.default_rng(0)
    P_true = rng.normal(size=(4, 12, 3)).astype(np.float32)
    predicted = P_true + 0.1
    meta = pd.DataFrame(
        {
            "window_id": [f"w{i}" for i in range(4)],
            "week": ["7days1", "7days1", "7days2", "7days2"],
            "with_traffic": [True, False, False, False],
        }
    )
    windows = WindowSet(
        X=np.zeros((4, 11, 8), np.float32),
        Y=P_true,
        p_last=np.zeros((4, 3), np.float32),
        P_true=P_true,
        meta=meta,
    )

    metrics = compute_metrics(predicted, windows, "val", "fitted")

    assert set(metrics) == {
        "split",
        "checkpoint",
        "n_windows",
        "overall",
        "by_horizon",
        "by_week",
        "by_traffic",
    }
    assert metrics["n_windows"] == 4
    assert set(metrics["overall"]) == {"ade", "fde", "ade_horiz", "err_z"}
    assert metrics["overall"]["ade"] == pytest.approx(ade(predicted, P_true))
    assert metrics["by_horizon"]["ade"] == pytest.approx(ade_by_horizon(predicted, P_true))
    assert set(metrics["by_week"]) == {"7days1", "7days2"}
    assert metrics["by_traffic"]["with_traffic"]["n"] == 1


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Prepare a working directory with the synthetic week and a one-week data configuration.

    Args:
        tmp_path: Pytest temporary folder.
        monkeypatch: Pytest fixture (working directory, validation tolerance).

    Returns:
        The working directory.
    """
    shutil.copytree(REPO_CONFIG_DIR, tmp_path / "configs")
    data_yaml = tmp_path / "configs" / "data.yaml"
    content = yaml.safe_load(data_yaml.read_text())
    content.update(weeks=["7days1"], val_fraction=0.2)
    data_yaml.write_text(yaml.safe_dump(content, sort_keys=False))
    write_synthetic_week(tmp_path / "data")
    monkeypatch.setattr(splits, "VAL_SHARE_TOLERANCE", 1.0)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_tune_train_evaluate_end_to_end(workdir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Tune writes k, train completes the run, evaluate rewrites val metrics, rerun skips."""
    assert cli.main(["tune", "--model", "constant_velocity"]) == 0
    grid = pd.read_csv(workdir / "runs" / "tune_constant_velocity" / "grid.csv")
    tuned_k = yaml.safe_load(
        (workdir / "configs" / "models" / "constant_velocity.yaml").read_text()
    )["params"]["k"]
    assert grid["k"].tolist() == [1, 2, 3, 5]
    assert tuned_k == int(grid.loc[grid["val_ade"].idxmin(), "k"])

    assert cli.main(["train", "--experiment", "main", "--models", "constant_velocity"]) == 0
    run_dir = workdir / "runs" / "main" / "constant_velocity" / "seed_1"
    record = load_run(run_dir)
    assert record.status == "completed"
    assert record.meta["stopped_by"] == "fit" and record.meta["n_train"] > 0
    assert record.meta["data_fingerprint"] is not None
    for path in (
        "config.yaml",
        "meta.json",
        "history.csv",
        "model.json",
        "eval/val/metrics.json",
        "predictions/val.parquet",
        "train.log",
    ):
        assert (run_dir / path).is_file(), path
    history = record.read_history()
    assert history["val_ade"].iloc[0] == pytest.approx(record.read_metrics("val")["overall"]["ade"])
    # synthetic flights are straight lines: constant velocity is exact
    assert record.read_metrics("val")["overall"]["ade"] < 1e-4

    (run_dir / "eval" / "val" / "metrics.json").unlink()
    assert cli.main(["evaluate", "--experiment", "main", "--split", "val"]) == 0
    assert record.read_metrics("val")["n_windows"] == record.meta["n_val"]

    capsys.readouterr()
    assert cli.main(["train", "--experiment", "main", "--models", "constant_velocity"]) == 0
    assert "skip" in capsys.readouterr().out

    model_file = workdir / "configs" / "models" / "constant_velocity.yaml"
    model_file.write_text(model_file.read_text().replace(f"k: {tuned_k}", f"k: {tuned_k + 10}"))
    assert cli.main(["train", "--experiment", "main", "--models", "constant_velocity"]) == 1
    assert "conflict" in capsys.readouterr().err

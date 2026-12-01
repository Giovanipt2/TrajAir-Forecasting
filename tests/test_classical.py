"""Tests of the classical baselines: Ridge, k-NN and LightGBM (EXECUTION_PLAN step 1.5).

Also covers the refit of a classical run whose ``model.joblib`` is missing (step 2.6) and
LightGBM's process-wide thread limit on macOS (step 3.1).
"""

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from synthetic import write_synthetic_week

from trajair_forecasting import cli
from trajair_forecasting.data import splits
from trajair_forecasting.data.windows import WindowSet
from trajair_forecasting.models import build_model
from trajair_forecasting.models.base import ModelContext
from trajair_forecasting.models.classical import (
    KNN,
    LightGBM,
    Ridge,
    flatten_features,
    lightgbm_features,
    lightgbm_max_threads,
)
from trajair_forecasting.registry.run import load_run

REPO_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
"""The repository's real configuration folder."""

FEATURES = ["dx", "dy", "dz", "x", "y", "z", "wind_x", "wind_y"]
"""Input features of the main protocol."""


def context(
    features: list[str] = FEATURES,
    x_mean: np.ndarray | None = None,
    x_std: np.ndarray | None = None,
    obs_len: int = 11,
    n_points: int = 12,
) -> ModelContext:
    """Build a model context for tests."""
    n = len(features)
    mean = np.zeros(n, np.float32) if x_mean is None else x_mean.astype(np.float32)
    std = np.ones(n, np.float32) if x_std is None else x_std.astype(np.float32)
    return ModelContext(features, mean, std, n_points, 10, obs_len)


def make_window_set(X: np.ndarray, Y: np.ndarray) -> WindowSet:
    """Wrap raw arrays into a ``WindowSet`` with minimal metadata."""
    n, _, _ = X.shape
    _, t_out, _ = Y.shape
    p_last = np.zeros((n, 3), dtype=np.float32)
    meta = pd.DataFrame({"window_id": [f"w{i}" for i in range(n)]})
    return WindowSet(
        X=X.astype(np.float32),
        Y=Y.astype(np.float32),
        p_last=p_last,
        P_true=Y.astype(np.float32),
        meta=meta,
    )


def test_flatten_features_produces_68_columns_with_last_wind() -> None:
    """Flattening keeps 11 × 6 step values plus the wind at ``t``."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5, 11, 8)).astype(np.float32)
    flat = flatten_features(X, context())

    assert flat.shape == (5, 68)
    assert flat.dtype == np.float32
    np.testing.assert_allclose(flat[:, :66], X[:, :, :6].reshape(5, 66))
    np.testing.assert_allclose(flat[:, 66:], X[:, -1, 6:8])


def test_flatten_features_handles_missing_wind_and_reordered_columns() -> None:
    """Feature lookup uses ``context.feature_index`` and omits wind if absent."""
    rng = np.random.default_rng(1)
    reordered = ["z", "y", "x", "dz", "dy", "dx"]
    X = rng.normal(size=(3, 11, 6)).astype(np.float32)
    flat = flatten_features(X, context(features=reordered))

    assert flat.shape == (3, 66)
    expected_dx_step0 = X[:, 0, reordered.index("dx")]
    np.testing.assert_allclose(flat[:, 0], expected_dx_step0)


def test_lightgbm_features_adds_handcrafted_quantities_at_t() -> None:
    """LightGBM features append speed, heading sin/cos, climb, wrapped turn, dist, bearing."""
    X = np.zeros((1, 11, 8), dtype=np.float32)
    # Step t-1: heading +170 deg; step t: heading -170 deg -> wrapped turn rate = +20 deg
    h_prev = math.radians(170.0)
    h_curr = math.radians(-170.0)
    X[0, -2, :2] = [math.cos(h_prev) * 0.05, math.sin(h_prev) * 0.05]
    X[0, -1, :6] = [math.cos(h_curr) * 0.04, math.sin(h_curr) * 0.04, 0.003, 3.0, 4.0, 0.5]

    feat = lightgbm_features(X, context())
    assert feat.shape == (1, 75)
    assert feat.dtype == np.float32

    engineered = feat[0, 68:]
    np.testing.assert_allclose(engineered[0], 0.04, atol=1e-6)  # horizontal speed
    np.testing.assert_allclose(engineered[1], math.sin(h_curr), atol=1e-6)  # sin(heading)
    np.testing.assert_allclose(engineered[2], math.cos(h_curr), atol=1e-6)  # cos(heading)
    np.testing.assert_allclose(engineered[3], 0.003, atol=1e-6)  # climb rate
    np.testing.assert_allclose(engineered[4], math.radians(20.0), atol=1e-5)  # wrapped turn rate
    np.testing.assert_allclose(engineered[5], 5.0, atol=1e-6)  # distance to origin
    np.testing.assert_allclose(engineered[6], math.atan2(-4.0, -3.0), atol=1e-6)  # origin bearing


def test_ridge_recovers_linear_coefficients_on_synthetic_problem() -> None:
    """With alpha = 0, Ridge recovers the linear mapping and reports exact n_params."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(300, 11, 8)).astype(np.float32)
    flat = flatten_features(X, context()).astype(np.float64)
    true_w = rng.normal(scale=0.2, size=(68, 36))
    true_b = rng.normal(scale=0.1, size=(36,))
    Y = (flat @ true_w + true_b).reshape(300, 12, 3).astype(np.float32)

    ctx = context(x_mean=X.mean(axis=(0, 1)), x_std=X.std(axis=(0, 1)))
    model = Ridge({"alpha": 0.0}, ctx)
    ds = make_window_set(X, Y)
    model.fit(ds, ds)

    preds = model.predict(X)
    assert preds.shape == (300, 12, 3) and preds.dtype == np.float32
    np.testing.assert_allclose(preds, Y, atol=1e-4)
    assert model.n_params() == 68 * 36 + 36

    # On unit-scaled context, recovered coef_ equals true_w.T directly
    unit_model = Ridge({"alpha": 0.0}, context())
    unit_model.fit(ds, ds)
    np.testing.assert_allclose(unit_model._estimator.coef_, true_w.T, atol=1e-4)
    np.testing.assert_allclose(unit_model._estimator.intercept_, true_b, atol=1e-4)


def test_knn_predicts_shape_and_exact_training_matches() -> None:
    """With 1-NN, predicting training samples returns their exact targets."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(20, 11, 8)).astype(np.float32)
    Y = rng.normal(size=(20, 12, 3)).astype(np.float32)
    ds = make_window_set(X, Y)

    model = KNN({"n_neighbors": 1, "weights": "distance"}, context())
    model.fit(ds, ds)
    preds = model.predict(X)

    assert preds.shape == (20, 12, 3) and preds.dtype == np.float32
    assert model.n_params() == 0
    np.testing.assert_allclose(preds, Y, atol=1e-5)


def test_lightgbm_fits_36_boosters_and_is_deterministic() -> None:
    """LightGBM fits 36 boosters with early stopping and reproduces identical outputs."""
    rng = np.random.default_rng(11)
    X_train = rng.normal(size=(60, 11, 8)).astype(np.float32)
    Y_train = rng.normal(size=(60, 12, 3)).astype(np.float32)
    X_val = rng.normal(size=(20, 11, 8)).astype(np.float32)
    Y_val = rng.normal(size=(20, 12, 3)).astype(np.float32)
    params = {
        "num_leaves": 7,
        "learning_rate": 0.1,
        "min_child_samples": 5,
        "feature_fraction": 0.8,
        "lambda_l2": 0.1,
        "num_boost_round": 20,
        "early_stopping_rounds": 5,
        "seed": 0,
    }
    m1 = LightGBM(params, context())
    m2 = LightGBM(params, context())
    m1.fit(make_window_set(X_train, Y_train), make_window_set(X_val, Y_val))
    m2.fit(make_window_set(X_train, Y_train), make_window_set(X_val, Y_val))

    p1 = m1.predict(X_val)
    p2 = m2.predict(X_val)
    assert p1.shape == (20, 12, 3) and p1.dtype == np.float32
    assert len(m1._estimator) == 36
    assert m1.n_params() > 0
    np.testing.assert_allclose(p1, p2)


@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("ridge", {"alpha": 1.0}),
        ("knn", {"n_neighbors": 3, "weights": "uniform"}),
        (
            "lightgbm",
            {
                "num_leaves": 7,
                "learning_rate": 0.1,
                "min_child_samples": 5,
                "feature_fraction": 1.0,
                "lambda_l2": 0.0,
                "num_boost_round": 10,
            },
        ),
    ],
)
def test_classical_save_load_round_trip(tmp_path: Path, name: str, params: dict) -> None:
    """Saved classical models reload from ``model.joblib`` with identical predictions."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(40, 11, 8)).astype(np.float32)
    Y = rng.normal(size=(40, 12, 3)).astype(np.float32)
    ds = make_window_set(X, Y)

    ctx = context()
    model = build_model(name, params, ctx)
    with pytest.raises(RuntimeError, match="fitted or loaded"):
        model.predict(X)
    with pytest.raises(FileNotFoundError):
        model.load(tmp_path)

    model.fit(ds, ds)
    model.save(tmp_path)
    assert (tmp_path / "model.joblib").is_file()

    restored = build_model(name, params, ctx)
    restored.load(tmp_path)
    np.testing.assert_allclose(restored.predict(X), model.predict(X))


def test_classical_invalid_params_raise() -> None:
    """Invalid hyperparameters fail fast in the constructor."""
    ctx = context()
    with pytest.raises(ValueError, match="alpha"):
        Ridge({"alpha": -1.0}, ctx)
    with pytest.raises(ValueError, match="n_neighbors"):
        KNN({"n_neighbors": 0, "weights": "uniform"}, ctx)
    with pytest.raises(ValueError, match="weights"):
        KNN({"n_neighbors": 3, "weights": "cosine"}, ctx)
    with pytest.raises(ValueError, match="num_leaves"):
        LightGBM(
            {
                "num_leaves": 1,
                "learning_rate": 0.1,
                "min_child_samples": 5,
                "feature_fraction": 0.9,
                "lambda_l2": 1.0,
            },
            ctx,
        )


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Prepare a working directory with the synthetic week and a one-week data configuration."""
    shutil.copytree(REPO_CONFIG_DIR, tmp_path / "configs")
    data_yaml = tmp_path / "configs" / "data.yaml"
    content = yaml.safe_load(data_yaml.read_text())
    content.update(weeks=["7days1"], val_fraction=0.2)
    data_yaml.write_text(yaml.safe_dump(content, sort_keys=False))
    lgb_yaml = tmp_path / "configs" / "models" / "lightgbm.yaml"
    lgb_cfg = yaml.safe_load(lgb_yaml.read_text())
    lgb_cfg["params"].update(num_leaves=7, min_child_samples=5, num_boost_round=15)
    lgb_yaml.write_text(yaml.safe_dump(lgb_cfg, sort_keys=False))
    write_synthetic_week(tmp_path / "data")
    monkeypatch.setattr(splits, "VAL_SHARE_TOLERANCE", 1.0)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_classical_cli_tune_train_and_evaluate_end_to_end(workdir: Path) -> None:
    """Ridge, k-NN and LightGBM run cleanly through the CLI on the synthetic week."""
    for model_name in ("ridge", "knn"):
        assert cli.main(["tune", "--model", model_name]) == 0
        assert (workdir / "runs" / f"tune_{model_name}" / "grid.csv").is_file()

    assert cli.main(["train", "--experiment", "main", "--models", "ridge", "knn", "lightgbm"]) == 0
    for model_name in ("ridge", "knn", "lightgbm"):
        run_dir = workdir / "runs" / "main" / model_name / "seed_1"
        record = load_run(run_dir)
        assert record.status == "completed"
        assert (run_dir / "model.joblib").is_file()
        assert (run_dir / "eval" / "val" / "metrics.json").is_file()
        assert (run_dir / "predictions" / "val.parquet").is_file()
        assert cli.main(["evaluate", "--experiment", "main", "--models", model_name]) == 0


def test_evaluate_refits_a_classical_run_without_its_model_file(workdir: Path) -> None:
    """A missing model.joblib is refitted (same metrics); a refit that differs is refused."""
    assert cli.main(["train", "--experiment", "main", "--models", "ridge"]) == 0
    run_dir = workdir / "runs" / "main" / "ridge" / "seed_1"
    metrics_path = run_dir / "eval" / "val" / "metrics.json"
    before = metrics_path.read_text()

    (run_dir / "model.joblib").unlink()
    assert cli.main(["evaluate", "--experiment", "main", "--models", "ridge"]) == 0
    assert (run_dir / "model.joblib").is_file()
    assert metrics_path.read_text() == before

    (run_dir / "model.joblib").unlink()
    meta_path = run_dir / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["best_val_ade"] += 0.01
    meta_path.write_text(json.dumps(meta))
    assert cli.main(["evaluate", "--experiment", "main", "--models", "ridge"]) == 1
    assert not (run_dir / "model.joblib").exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="the OpenMP clash only happens on macOS")
def test_lightgbm_caps_its_global_threads_on_macos() -> None:
    """Building a LightGBM model on macOS sets LightGBM's global thread limit to 1.

    The limit also covers loading a saved model, which ``num_threads`` does not reach and
    which crashes once PyTorch's OpenMP runtime is loaded.
    """
    LightGBM(
        {
            "num_leaves": 7,
            "learning_rate": 0.1,
            "min_child_samples": 5,
            "feature_fraction": 0.9,
            "lambda_l2": 1.0,
        },
        context(),
    )
    assert lightgbm_max_threads() == 1

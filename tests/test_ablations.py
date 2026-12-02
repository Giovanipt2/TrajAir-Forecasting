"""Tests of the Phase 4 (ablation) building blocks.

Covers the noise augmentation, the noise settings in the config, the neighbour features of
the classical models, the experiment-aware Optuna tuning and the common-window metrics.
"""

import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from synthetic import CONFIG, WEEK, write_synthetic_week
from test_optuna_search import _setup_workspace, _TinyMLP

from trajair_forecasting.config import (
    config_hash,
    from_yaml,
    load_run_config,
    to_yaml,
)
from trajair_forecasting.data.cache import load_window_set, prepare_data
from trajair_forecasting.evaluation.common import (
    common_window_ids,
    metrics_on_windows,
    window_ids,
)
from trajair_forecasting.evaluation.evaluate import positions_table
from trajair_forecasting.models import MODEL_CLASSES
from trajair_forecasting.models.base import ModelContext
from trajair_forecasting.models.classical import flatten_features
from trajair_forecasting.models.network import network_forecaster
from trajair_forecasting.training.augment import augment_for, position_noise
from trajair_forecasting.tuning.optuna_search import optuna_search, study_dir_for
from trajair_forecasting.tuning.spaces import OPTUNA_SPACES_WIDE, sample_optuna_params

REPO_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
FEATURES = ["dx", "dy", "dz", "x", "y", "z", "wind_x", "wind_y"]
NEIGHBOR = ["nb_dx", "nb_dy", "nb_dz", "nb_dist", "nb_present"]


def _raw_batch(features: list[str], batch: int = 4, steps: int = 11) -> torch.Tensor:
    """Build a consistent raw batch: straight tracks with displacements matching positions."""
    generator = torch.Generator().manual_seed(0)
    start = torch.rand(batch, 1, 3, generator=generator)
    velocity = torch.rand(batch, 1, 3, generator=generator) * 0.05
    time = torch.arange(1, steps + 1, dtype=torch.float32)[None, :, None]
    positions = start + velocity * time
    columns = {
        "x": positions[..., 0],
        "y": positions[..., 1],
        "z": positions[..., 2],
        "dx": velocity[..., 0].expand(batch, steps),
        "dy": velocity[..., 1].expand(batch, steps),
        "dz": velocity[..., 2].expand(batch, steps),
        "wind_x": torch.full((batch, steps), 1.5),
        "wind_y": torch.full((batch, steps), -0.5),
        "nb_dx": torch.full((batch, steps), 0.3),
        "nb_dy": torch.full((batch, steps), 0.4),
        "nb_dz": torch.zeros(batch, steps),
        "nb_dist": torch.full((batch, steps), 0.5),
        "nb_present": torch.tensor([1.0, 0.0, 1.0, 0.0])[:batch, None].expand(batch, steps),
    }
    return torch.stack([columns[name] for name in features], dim=-1)


def test_zero_noise_is_off_and_changes_nothing() -> None:
    """σ = 0 gives no augmentation, and position_noise(0, 0) is the identity."""
    base = load_run_config("main", "mlp", 1, REPO_CONFIG_DIR).train
    assert augment_for(base, FEATURES) is None
    inputs, offsets = _raw_batch(FEATURES), torch.rand(4, 12, 3)
    out_inputs, out_offsets = position_noise(0.0, 0.0, FEATURES)(inputs, offsets)
    # equal up to float rounding (displacements are recomputed from the positions)
    assert torch.allclose(out_inputs, inputs, atol=1e-6) and torch.equal(out_offsets, offsets)


def test_noise_keeps_inputs_consistent_and_the_future_fixed() -> None:
    """Displacements match the noisy positions, wind is untouched, the future is unchanged."""
    torch.manual_seed(0)
    inputs, offsets = _raw_batch(FEATURES), torch.rand(4, 12, 3)
    out, out_offsets = position_noise(0.01, 0.005, FEATURES)(inputs, offsets)
    pos, dpos, wind = [3, 4, 5], [0, 1, 2], [6, 7]

    assert not torch.allclose(out[:, :, pos], inputs[:, :, pos])
    assert torch.allclose(out[:, 1:, dpos], out[:, 1:, pos] - out[:, :-1, pos], atol=1e-6)
    assert torch.equal(out[:, :, wind], inputs[:, :, wind])
    # absolute future = last position + offset, identical before and after the noise
    future_before = inputs[:, -1:, pos] + offsets
    future_after = out[:, -1:, pos] + out_offsets
    assert torch.allclose(future_before, future_after, atol=1e-6)


def test_noise_shifts_present_neighbours_only() -> None:
    """Neighbour offsets follow the own-position noise where a neighbour is present."""
    features = FEATURES + NEIGHBOR
    torch.manual_seed(1)
    inputs, offsets = _raw_batch(features), torch.zeros(4, 12, 3)
    out, _ = position_noise(0.01, 0.005, features)(inputs, offsets)
    nb = [features.index(name) for name in ("nb_dx", "nb_dy", "nb_dz")]
    own = [features.index(name) for name in ("x", "y", "z")]
    dist = features.index("nb_dist")

    present, absent = [0, 2], [1, 3]
    other_before = inputs[present][:, :, own] + inputs[present][:, :, nb]
    other_after = out[present][:, :, own] + out[present][:, :, nb]
    assert torch.allclose(other_before, other_after, atol=1e-6)
    assert torch.allclose(
        out[present][:, :, dist], torch.linalg.vector_norm(out[present][:, :, nb], dim=-1)
    )
    assert torch.equal(out[absent][:, :, nb], inputs[absent][:, :, nb])
    assert torch.equal(out[absent][:, :, dist], inputs[absent][:, :, dist])


def test_noise_settings_keep_existing_hashes_and_accept_overrides(tmp_path: Path) -> None:
    """Noise fields default to 0, stay out of the hash at 0 and can be overridden."""
    config = load_run_config("main", "gru", 1, REPO_CONFIG_DIR)
    assert (config.train.noise_xy_km, config.train.noise_z_km) == (0.0, 0.0)

    # a saved run configuration written before the noise fields existed still loads
    old = yaml.safe_load(to_yaml(config))
    del old["train"]["noise_xy_km"], old["train"]["noise_z_km"]
    reloaded = from_yaml(yaml.safe_dump(old))
    assert reloaded == config and config_hash(reloaded) == config_hash(config)

    noisy = dataclasses.replace(config, train=dataclasses.replace(config.train, noise_xy_km=0.002))
    assert config_hash(noisy) != config_hash(config)

    config_dir = tmp_path / "configs"
    shutil.copytree(REPO_CONFIG_DIR, config_dir)
    (config_dir / "experiments" / "abl_x.yaml").write_text(
        "name: abl_x\nmodels: [gru]\nseeds: [1]\ntest_unlocked: false\n"
        "overrides:\n  train.noise_xy_km: 0.0035\n  train.noise_z_km: 0.002\n"
    )
    overridden = load_run_config("abl_x", "gru", 1, config_dir)
    assert (overridden.train.noise_xy_km, overridden.train.noise_z_km) == (0.0035, 0.002)
    assert augment_for(overridden.train, FEATURES) is not None


def test_classical_flatten_appends_neighbour_columns_at_t() -> None:
    """With neighbour features, the 5 neighbour columns at t follow the wind."""
    features = FEATURES + NEIGHBOR
    X = np.random.default_rng(0).normal(size=(3, 11, len(features))).astype(np.float32)
    context = ModelContext(features, np.zeros(13), np.ones(13), 12, 10, 11)
    flat = flatten_features(X, context)
    assert flat.shape == (3, 6 * 11 + 2 + 5)
    np.testing.assert_array_equal(flat[:, -5:], X[:, -1, 8:])


def test_wide_space_samples_bigger_networks() -> None:
    """The wide spaces cover every network and include the larger sizes."""
    import optuna

    assert set(OPTUNA_SPACES_WIDE) == {"mlp", "gru", "transformer"}
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    trial = study.ask()
    params, train = sample_optuna_params("transformer", trial, "wide")
    assert params["d_model"] in (64, 128, 256) and params["num_layers"] in (1, 2, 3, 4, 6)
    assert params["d_model"] % params["num_heads"] == 0
    assert set(train) == {"lr", "batch_size"}
    with pytest.raises(KeyError):
        sample_optuna_params("lightgbm", study.ask(), "wide")


def test_ablation_tuning_never_touches_the_main_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tuning an ablation writes only its own folder, figures and experiment overrides."""
    config_dir, data_root = _setup_workspace(tmp_path)
    monkeypatch.setitem(MODEL_CLASSES, "mlp", network_forecaster(_TinyMLP))
    exp_path = config_dir / "experiments" / "abl_tuned_mlp.yaml"
    exp_path.write_text(
        "name: abl_tuned_mlp\nmodels: [mlp]\nseeds: [1, 2, 3]\ntest_unlocked: false\n"
        "overrides:\n  train.noise_xy_km: 0.0035\n  train.noise_z_km: 0.002\n"
    )
    model_yaml = (config_dir / "models" / "mlp.yaml").read_bytes()

    result = optuna_search(
        "mlp",
        trials=2,
        experiment="abl_tuned_mlp",
        config_dir=config_dir,
        data_root=data_root,
        runs_root=tmp_path / "runs",
        report_dir=tmp_path / "report",
        device="cpu",
        max_epochs=2,
        patience=2,
        space="wide",
        timeout_min=5,
    )

    assert study_dir_for("mlp", "abl_tuned_mlp", tmp_path / "runs") == (
        tmp_path / "runs" / "abl_tuned_mlp" / "optuna_mlp"
    )
    assert (tmp_path / "runs" / "abl_tuned_mlp" / "optuna_mlp" / "study.db").is_file()
    assert not (tmp_path / "runs" / "optuna_mlp").exists()
    assert (config_dir / "models" / "mlp.yaml").read_bytes() == model_yaml
    assert result.config_path == exp_path
    assert (
        tmp_path / "report" / "figures" / "optuna" / "mlp" / "abl_tuned_mlp" / "history.png"
    ).is_file()

    overrides = yaml.safe_load(exp_path.read_text())["overrides"]
    assert overrides["train.noise_xy_km"] == 0.0035  # the data / training changes are kept
    assert overrides["model.params.hidden_size"] == result.best_params["hidden_size"]
    assert overrides["train.lr"] == result.best_params["lr"]
    tuned = load_run_config("abl_tuned_mlp", "mlp", 1, config_dir)
    assert tuned.model.params["num_layers"] == result.best_params["num_layers"]


def test_ablation_tuning_refuses_multi_model_experiments(tmp_path: Path) -> None:
    """Tuned values would be shared by all models of an experiment: refused."""
    config_dir, data_root = _setup_workspace(tmp_path)
    (config_dir / "experiments" / "abl_two.yaml").write_text(
        "name: abl_two\nmodels: [mlp, gru]\nseeds: [1]\ntest_unlocked: false\noverrides: {}\n"
    )
    with pytest.raises(ValueError, match="must list only"):
        optuna_search(
            "mlp",
            trials=1,
            experiment="abl_two",
            config_dir=config_dir,
            data_root=data_root,
            runs_root=tmp_path / "runs",
        )


def test_metrics_on_windows_matches_a_known_error(tmp_path: Path) -> None:
    """Predictions 0.1 km off in x give ADE 0.1 on any subset; unknown ids are missing."""
    data_root = write_synthetic_week(tmp_path / "data")
    cache_dir, _ = prepare_data(CONFIG, data_root, tmp_path / "cache")
    val = load_window_set(cache_dir, "val")
    ids = window_ids(cache_dir)
    assert list(ids) == list(val.meta["window_id"])
    assert list(common_window_ids([cache_dir, cache_dir])) == sorted(ids)

    run_dir = tmp_path / "runs" / "abl_x" / "mlp" / "seed_1"
    (run_dir / "predictions").mkdir(parents=True)
    (run_dir / "meta.json").write_text(json.dumps({"data_fingerprint": cache_dir.name}))
    shifted = val.P_true + np.array([0.1, 0.0, 0.0], dtype=np.float32)
    positions_table(ids, shifted).to_parquet(run_dir / "predictions" / "val.parquet")

    subset = np.array([*ids[::2], f"{WEEK}/val/none/0/0"])
    metrics = metrics_on_windows(run_dir, subset, cache_root=tmp_path / "cache")
    assert metrics["ade"] == pytest.approx(0.1, abs=1e-5)
    assert metrics["n_windows"] == len(ids[::2]) and metrics["n_missing"] == 1

"""Tests of the Optuna hyperparameter search (EXECUTION_PLAN steps 1.5 and 2.3)."""

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pytest
import torch
import yaml
from torch import nn

from tests.synthetic import WEEK, write_synthetic_week
from trajair_forecasting.data.windows import WindowSet
from trajair_forecasting.models import MODEL_CLASSES
from trajair_forecasting.models.base import Forecaster, ModelContext
from trajair_forecasting.models.network import network_forecaster
from trajair_forecasting.registry.run import load_run
from trajair_forecasting.tuning.optuna_search import optuna_search
from trajair_forecasting.tuning.spaces import (
    OPTUNA_SPACES,
    sample_optuna_params,
    split_optuna_params,
)

REPO_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


class _DummyClassical(Forecaster):
    """Minimal classical forecaster whose validation error depends on ``num_leaves``."""

    family = "classical"

    def fit(self, train: WindowSet, val: WindowSet, record: Any = None) -> None:
        self._scale = float(self.params["num_leaves"]) / 100.0

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full((len(X), self.context.n_points, 3), self._scale, dtype=np.float32)

    def save(self, run_dir: Path) -> None:
        pass

    def load(self, run_dir: Path) -> None:
        pass


class _TinyMLP(nn.Module):
    """Minimal PyTorch module accepting the MLP hyperparameter keys."""

    def __init__(
        self,
        n_features: int,
        obs_len: int,
        n_points: int,
        num_layers: int = 1,
        hidden_size: int = 16,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_points = n_points
        self.head = nn.Linear(n_features * obs_len, 3 * n_points)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x.flatten(1))


def _setup_workspace(tmp_path: Path) -> tuple[Path, Path]:
    """Create a temporary config dir (single synthetic week) and synthetic data root."""
    config_dir = tmp_path / "configs"
    shutil.copytree(REPO_CONFIG_DIR, config_dir)
    data_cfg = yaml.safe_load((config_dir / "data.yaml").read_text(encoding="utf-8"))
    data_cfg["weeks"] = [WEEK]
    (config_dir / "data.yaml").write_text(yaml.safe_dump(data_cfg, sort_keys=False), encoding="utf-8")
    data_root = write_synthetic_week(tmp_path / "data")
    return config_dir, data_root


def test_sample_optuna_params_covers_all_models() -> None:
    """Every Optuna model samples valid hyperparameters (and Transformer heads divide d_model)."""
    study = optuna.create_study(direction="minimize")
    for model in OPTUNA_SPACES:
        trial = study.ask()
        model_params, train_params = sample_optuna_params(model, trial)
        assert isinstance(model_params, dict)
        if model == "lightgbm":
            assert train_params == {}
        else:
            assert set(train_params) == {"lr", "batch_size"}
        if model == "transformer":
            assert model_params["d_model"] % model_params["num_heads"] == 0
        study.tell(trial, 1.0)


def test_split_optuna_params_separates_model_and_train_keys() -> None:
    """``split_optuna_params`` routes ``lr`` and ``batch_size`` to ``train``."""
    model_params, train_params = split_optuna_params(
        {"num_layers": 2, "hidden_size": 256, "dropout": 0.1, "lr": 1e-3, "batch_size": 256}
    )
    assert model_params == {"num_layers": 2, "hidden_size": 256, "dropout": 0.1}
    assert train_params == {"lr": 1e-3, "batch_size": 256}


def test_optuna_search_classical_writes_study_yaml_and_figures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Classical Optuna search writes ``study.db``, updates the YAML and saves figures."""
    config_dir, data_root = _setup_workspace(tmp_path)
    monkeypatch.setitem(MODEL_CLASSES, "lightgbm", _DummyClassical)

    result = optuna_search(
        "lightgbm",
        trials=2,
        config_dir=config_dir,
        data_root=data_root,
        runs_root=tmp_path / "runs",
        report_dir=tmp_path / "report",
    )

    assert result.storage_path == tmp_path / "runs" / "optuna_lightgbm" / "study.db"
    assert result.storage_path.is_file()
    assert (tmp_path / "report" / "figures" / "optuna_lightgbm_history.png").is_file()
    assert (tmp_path / "report" / "figures" / "optuna_lightgbm_importances.png").is_file()

    updated = yaml.safe_load(result.config_path.read_text(encoding="utf-8"))
    for key, val in result.best_params.items():
        assert updated["params"][key] == val


def test_optuna_search_network_creates_light_runs_and_updates_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Network Optuna search creates light trial folders without checkpoints or figures."""
    config_dir, data_root = _setup_workspace(tmp_path)
    monkeypatch.setitem(MODEL_CLASSES, "mlp", network_forecaster(_TinyMLP))

    result = optuna_search(
        "mlp",
        trials=2,
        config_dir=config_dir,
        data_root=data_root,
        runs_root=tmp_path / "runs",
        report_dir=tmp_path / "report",
        device="cpu",
        max_epochs=2,
        patience=2,
    )

    study_dir = tmp_path / "runs" / "optuna_mlp"
    assert (study_dir / "study.db").is_file()
    for trial_idx in (0, 1):
        trial_dir = study_dir / f"trial_{trial_idx:03d}"
        assert (trial_dir / "config.yaml").is_file()
        assert (trial_dir / "history.csv").is_file()
        assert not (trial_dir / "checkpoints").exists()
        assert not (trial_dir / "predictions").exists()
        record = load_run(trial_dir)
        assert record.meta["trial_number"] == trial_idx
        assert record.meta["status"] == "completed"

    updated = yaml.safe_load(result.config_path.read_text(encoding="utf-8"))
    assert updated["train"]["lr"] == result.best_params["lr"]
    assert updated["train"]["batch_size"] == result.best_params["batch_size"]
    assert updated["params"]["num_layers"] == result.best_params["num_layers"]
    assert updated["params"]["hidden_size"] == result.best_params["hidden_size"]
    assert updated["params"]["dropout"] == result.best_params["dropout"]

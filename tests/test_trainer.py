"""Tests of the network trainer (EXECUTION_PLAN step 2.1).

A tiny MLP (``TinyNet``) is registered as model ``tiny_net`` for the duration of each test
and trained through the real command line on the synthetic week of ``tests/synthetic.py``.
"""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from synthetic import write_synthetic_week

from trajair_forecasting import cli, models
from trajair_forecasting.config import SchedulerConfig, TrainConfig
from trajair_forecasting.data import splits
from trajair_forecasting.data.windows import WindowSet
from trajair_forecasting.models.base import ModelContext
from trajair_forecasting.models.network import network_forecaster
from trajair_forecasting.registry.checkpoint import (
    best_checkpoint_path,
    last_checkpoint_path,
    load_checkpoint,
)
from trajair_forecasting.registry.run import load_run
from trajair_forecasting.training import trainer
from trajair_forecasting.training.trainer import HISTORY_COLUMNS, WarmupPlateau, fit_network

REPO_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
"""The repository's real configuration folder."""


class TinyNet(torch.nn.Module):
    """Flatten → linear → ReLU → dropout → linear, with the 2.2 module contract."""

    def __init__(
        self, n_features: int, obs_len: int, n_points: int, hidden: int = 16, dropout: float = 0.1
    ) -> None:
        """Build the network.

        Args:
            n_features: Input features per step.
            obs_len: Observed steps.
            n_points: Predicted points.
            hidden: Hidden width.
            dropout: Dropout probability.
        """
        super().__init__()
        self.n_points = n_points
        self.layers = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(n_features * obs_len, hidden),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, 3 * n_points),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(B, obs_len, F)`` to offsets ``(B, n_points, 3)``."""
        return self.layers(x).reshape(-1, self.n_points, 3)


class AnalyticNet(TinyNet):
    """TinyNet that declares its own FLOPs count."""

    def analytical_flops(self) -> int:
        """Return a fixed, recognisable count."""
        return 1234


TRAIN_SETTINGS = {
    "optimizer": "adamw",
    "lr": 0.005,
    "weight_decay": 0.0001,
    "batch_size": 32,
    "max_epochs": 6,
    "patience": 10,
    "grad_clip": 1.0,
    "scheduler": {"warmup_epochs": 2, "plateau_factor": 0.5, "plateau_patience": 2},
}
"""Training settings of ``tiny_net`` (small and fast)."""


def make_workdir(root: Path, monkeypatch: pytest.MonkeyPatch, **train_changes: object) -> Path:
    """Write configs (one-week data, model ``tiny_net``, experiment ``exp``) and the synthetic week.

    Args:
        root: Working directory to create.
        monkeypatch: Pytest fixture (registry, tolerance, working directory).
        **train_changes: Changes to :data:`TRAIN_SETTINGS`.

    Returns:
        The working directory (also made the current directory).
    """
    shutil.copytree(REPO_CONFIG_DIR, root / "configs")
    data_yaml = root / "configs" / "data.yaml"
    data = yaml.safe_load(data_yaml.read_text())
    data.update(weeks=["7days1"], val_fraction=0.2)
    data_yaml.write_text(yaml.safe_dump(data, sort_keys=False))
    model = {
        "family": "deep",
        "params": {"hidden": 16, "dropout": 0.1},
        "train": {**TRAIN_SETTINGS, **train_changes},
    }
    (root / "configs" / "models" / "tiny_net.yaml").write_text(
        yaml.safe_dump(model, sort_keys=False)
    )
    experiment = {
        "name": "exp",
        "models": ["tiny_net"],
        "seeds": [1],
        "test_unlocked": False,
        "overrides": {},
    }
    (root / "configs" / "experiments" / "exp.yaml").write_text(
        yaml.safe_dump(experiment, sort_keys=False)
    )
    write_synthetic_week(root / "data")
    monkeypatch.setitem(models.MODEL_CLASSES, "tiny_net", network_forecaster(TinyNet))
    monkeypatch.setattr(splits, "VAL_SHARE_TOLERANCE", 1.0)
    monkeypatch.chdir(root)
    return root


def run_dir(root: Path) -> Path:
    """Return the run folder of ``exp/tiny_net/seed_1`` under a working directory."""
    return root / "runs" / "exp" / "tiny_net" / "seed_1"


def train_cli() -> int:
    """Train the experiment on the CPU through the command line."""
    return cli.main(["train", "--experiment", "exp", "--device", "cpu"])


def test_smoke_training_completes_a_full_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tiny network trains, writes every §4.4 file, and learns (validation ADE decreases)."""
    root = make_workdir(tmp_path / "w", monkeypatch)

    assert train_cli() == 0

    folder = run_dir(root)
    record = load_run(folder)
    history = record.read_history()
    assert record.status == "completed"
    assert list(history.columns) == list(HISTORY_COLUMNS)
    assert history["epoch"].tolist() == [1, 2, 3, 4, 5, 6]
    assert history["val_ade"].iloc[-1] < history["val_ade"].iloc[0]
    for path in (
        "checkpoints/best.pt",
        "checkpoints/last.pt",
        "eval/val/metrics.json",
        "predictions/val.parquet",
        "figures/val_windows_epoch_005.png",
    ):
        assert (folder / path).is_file(), path
    meta = record.meta
    assert meta["stopped_by"] == "max_epochs" and meta["epochs_run"] == 6
    assert meta["n_params"] == sum(p.numel() for p in TinyNet(8, 11, 12).parameters())
    assert meta["flops_method"] == "flop_counter" and meta["flops_per_sample"] > 0
    assert meta["checkpoint_bytes"] > 0 and meta["train_time_s"] > 0
    assert record.read_metrics("val")["checkpoint"] == "best"


def test_training_stops_early(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With a negligible learning rate, validation ADE stalls and patience stops training."""
    root = make_workdir(tmp_path / "w", monkeypatch, lr=1e-12, patience=2, max_epochs=20)

    assert train_cli() == 0

    meta = load_run(run_dir(root)).meta
    assert meta["stopped_by"] == "early_stopping"
    assert meta["epochs_run"] < 20


def test_evaluation_uses_the_best_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``evaluate`` reloads best.pt: its validation ADE is the best epoch's, not the last one's."""
    root = make_workdir(tmp_path / "w", monkeypatch)
    assert train_cli() == 0
    record = load_run(run_dir(root))
    (run_dir(root) / "eval" / "val" / "metrics.json").unlink()

    assert cli.main(["evaluate", "--experiment", "exp", "--split", "val"]) == 0

    best = load_checkpoint(best_checkpoint_path(run_dir(root)))
    assert best["epoch"] == record.meta["best_epoch"]
    assert record.read_metrics("val")["overall"]["ade"] == pytest.approx(
        record.meta["best_val_ade"], rel=1e-5
    )


class SimulatedKill(Exception):
    """Raised to simulate a process killed after a checkpoint."""


def test_resume_after_interrupt_matches_uninterrupted_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """6 epochs in one go == 3 epochs, killed, resumed: same best weights, history and metrics."""
    root_a = make_workdir(tmp_path / "a", monkeypatch)
    assert train_cli() == 0

    root_b = make_workdir(tmp_path / "b", monkeypatch)
    original_save_last = trainer.save_last

    def save_then_die(run_dir_: Path, **kwargs: object) -> Path:
        """Save last.pt, then kill the process after epoch 3."""
        path = original_save_last(run_dir_, **kwargs)
        if kwargs["epoch"] == 3:
            raise SimulatedKill
        return path

    monkeypatch.setattr(trainer, "save_last", save_then_die)
    with pytest.raises(SimulatedKill):
        train_cli()
    assert load_run(run_dir(root_b)).status == "failed"
    assert load_checkpoint(last_checkpoint_path(run_dir(root_b)))["epoch"] == 3
    monkeypatch.setattr(trainer, "save_last", original_save_last)

    assert train_cli() == 0  # resolve_run_state: failed + last.pt -> resume

    history_a = load_run(run_dir(root_a)).read_history().drop(columns="epoch_time_s")
    history_b = load_run(run_dir(root_b)).read_history().drop(columns="epoch_time_s")
    pd.testing.assert_frame_equal(history_a, history_b)
    weights_a = load_checkpoint(best_checkpoint_path(run_dir(root_a)))["model"]
    weights_b = load_checkpoint(best_checkpoint_path(run_dir(root_b)))["model"]
    assert all(torch.equal(weights_a[k], weights_b[k]) for k in weights_a)
    assert load_run(run_dir(root_b)).read_metrics("val") == load_run(run_dir(root_a)).read_metrics(
        "val"
    )
    assert load_run(run_dir(root_b)).status == "completed"


def random_windows(n: int, seed: int = 0) -> WindowSet:
    """Build random in-memory windows (no file needed).

    Args:
        n: Number of windows.
        seed: Generator seed.

    Returns:
        Windows with random inputs and offsets.
    """
    rng = np.random.default_rng(seed)
    Y = rng.normal(size=(n, 12, 3)).astype(np.float32)
    meta = pd.DataFrame({"window_id": [f"w{i}" for i in range(n)]})
    return WindowSet(
        X=rng.normal(size=(n, 11, 8)).astype(np.float32),
        Y=Y,
        p_last=np.zeros((n, 3), np.float32),
        P_true=Y,
        meta=meta,
    )


def overfit_config(**changes: object) -> TrainConfig:
    """Training settings that let a network memorise one batch.

    Args:
        **changes: Changes to the defaults.

    Returns:
        The training configuration.
    """
    values = {
        "optimizer": "adamw",
        "lr": 0.01,
        "weight_decay": 0.0,
        "batch_size": 32,
        "max_epochs": 400,
        "patience": 400,
        "grad_clip": 1.0,
        "scheduler": SchedulerConfig(warmup_epochs=0, plateau_factor=0.5, plateau_patience=400),
    }
    values.update(changes)
    return TrainConfig(**values)


def test_overfit_one_batch() -> None:
    """On a single batch, the training loss goes near zero."""
    torch.manual_seed(0)
    windows = random_windows(32)
    rows = []

    fit_network(
        TinyNet(8, 11, 12, hidden=128, dropout=0.0),
        windows,
        windows,
        overfit_config(),
        x_mean=np.zeros(8, np.float32),
        x_std=np.ones(8, np.float32),
        device=torch.device("cpu"),
        epoch_callback=lambda epoch, row: rows.append(row["train_loss"]),
    )

    assert rows[0] > 0.5
    assert rows[-1] < 1e-3


def test_augmentation_hook_sees_every_training_batch() -> None:
    """The augmentation receives raw batches and its output is what the network trains on."""
    calls = []

    def augment(inputs: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Record the batch size and pass the batch through."""
        calls.append(inputs.shape[0])
        return inputs, targets

    windows = random_windows(70)
    fit_network(
        TinyNet(8, 11, 12),
        windows,
        windows,
        overfit_config(max_epochs=2),
        x_mean=np.zeros(8, np.float32),
        x_std=np.ones(8, np.float32),
        device=torch.device("cpu"),
        augment=augment,
    )

    assert calls == [32, 32, 6, 32, 32, 6]


def test_warmup_then_plateau_schedule() -> None:
    """Lr rises linearly over the warmup epochs, then halves after a validation plateau."""
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.3)
    scheduler = WarmupPlateau(
        optimizer, 0.3, SchedulerConfig(warmup_epochs=3, plateau_factor=0.5, plateau_patience=1)
    )

    lrs = []
    for epoch in range(1, 8):
        lrs.append(scheduler.start_epoch(epoch))
        scheduler.step(1.0, epoch)  # validation ADE never improves

    assert lrs[:3] == pytest.approx([0.1, 0.2, 0.3])
    assert lrs[-1] < 0.3
    restored = WarmupPlateau(
        torch.optim.AdamW(model.parameters(), lr=0.3), 0.3, SchedulerConfig(3, 0.5, 1)
    )
    restored.load_state_dict(scheduler.state_dict())
    assert restored.state_dict() == scheduler.state_dict()


def test_flops_use_analytical_count_when_declared() -> None:
    """A module with analytical_flops() reports it; otherwise PyTorch's counter is used."""
    ctx = ModelContext(
        [f"f{i}" for i in range(8)], np.zeros(8, np.float32), np.ones(8, np.float32), 12, 10, 11
    )

    assert network_forecaster(AnalyticNet)({}, ctx).flops_per_sample() == (1234, "analytical")
    flops, method = network_forecaster(TinyNet)({}, ctx).flops_per_sample()
    assert method == "flop_counter" and flops == 2 * (88 * 16 + 16 * 36)


def test_network_fit_needs_its_record() -> None:
    """Networks read their training settings from the run record."""
    ctx = ModelContext(
        [f"f{i}" for i in range(8)], np.zeros(8, np.float32), np.ones(8, np.float32), 12, 10, 11
    )
    windows = random_windows(8)

    with pytest.raises(ValueError, match="RunRecord"):
        network_forecaster(TinyNet)({}, ctx).fit(windows, windows, None)

"""Tests of the checkpointer and the start / skip / resume / conflict logic (EXECUTION_PLAN 0.6).

The resume-equivalence tests train a tiny network on CPU with a minimal loop that follows
the end-of-epoch order of :mod:`trajair_forecasting.registry.checkpoint` (early stopping,
history row, ``best.pt``, ``last.pt``), with shuffled batches and dropout so that every
saved state (weights, optimizer, scheduler, early stopping, RNG) matters.
"""

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from trajair_forecasting.config import RunConfig, config_hash, load_run_config
from trajair_forecasting.registry.checkpoint import (
    best_checkpoint_path,
    last_checkpoint_path,
    load_checkpoint,
    restore_training_state,
    save_best,
    save_last,
)
from trajair_forecasting.registry.run import RunRecord, load_run, run_dir_for
from trajair_forecasting.registry.state import resolve_run_state
from trajair_forecasting.training.early_stopping import EarlyStopping
from trajair_forecasting.utils.io import truncate_csv
from trajair_forecasting.utils.seed import capture_rng_state, restore_rng_state, set_seed

REPO_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
"""The repository's real configuration folder."""


class SimulatedKill(Exception):
    """Raised by the test loop to simulate a process killed during training."""


def gru_config() -> RunConfig:
    """Return the real configuration of run main/gru/seed_1.

    Returns:
        The run configuration.
    """
    return load_run_config("main", "gru", 1, REPO_CONFIG_DIR)


def tiny_model() -> torch.nn.Module:
    """Build a tiny network with dropout (its masks depend on the torch RNG).

    Returns:
        The network.
    """
    return torch.nn.Sequential(
        torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(16, 3)
    )


def synthetic_data() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a fixed regression problem, independent of the global RNG.

    Returns:
        Training inputs and targets, validation inputs and targets.
    """
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(96, 8, generator=generator)
    y = x[:, :3] * 2.0 + 0.1 * torch.randn(96, 3, generator=generator)
    return x[:64], y[:64], x[64:], y[64:]


def run_training(
    runs_root: Path,
    total_epochs: int,
    kill_after: int | None = None,
    kill_before_checkpoint_at: int | None = None,
) -> torch.nn.Module:
    """Train (or resume) run main/gru/seed_1 for up to ``total_epochs`` epochs.

    Args:
        runs_root: Root folder of the runs.
        total_epochs: Last epoch to train.
        kill_after: Epoch after whose ``last.pt`` the process is "killed".
        kill_before_checkpoint_at: Epoch whose history row is written but whose
            checkpoints are not (kill between steps 2 and 4).

    Returns:
        The trained model.

    Raises:
        SimulatedKill: When one of the kill points is reached.
    """
    config = gru_config()
    run_dir = run_dir_for("main", "gru", 1, runs_root)
    current_hash = config_hash(config)
    action = resolve_run_state(run_dir, current_hash)
    assert action in ("start", "resume")

    set_seed(config.seed)
    x_train, y_train, x_val, y_val = synthetic_data()
    model = tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-2, weight_decay=1.0e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=1)
    early_stopping = EarlyStopping(patience=10)

    if action == "start":
        record = RunRecord("main", "gru", 1, config, runs_root=runs_root, overwrite=True)
        start_epoch = 1
    else:
        record = load_run(run_dir)
        last_epoch = restore_training_state(
            load_checkpoint(last_checkpoint_path(run_dir)),
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            early_stopping=early_stopping,
            config_hash=current_hash,
        )
        truncate_csv(record.history_path, last_epoch)
        record.update_meta(status="running")
        start_epoch = last_epoch + 1

    for epoch in range(start_epoch, total_epochs + 1):
        model.train()
        losses = []
        for batch in torch.randperm(len(x_train)).split(16):
            optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(model(x_train[batch]), y_train[batch])
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            val_loss = torch.nn.functional.mse_loss(model(x_val), y_val).item()
        lr = optimizer.param_groups[0]["lr"]

        improved = early_stopping.step(val_loss, epoch)
        record.log_epoch(
            epoch=epoch,
            lr=lr,
            train_loss=float(np.mean(losses)),
            val_loss=val_loss,
            is_best=improved,
        )
        if epoch == kill_before_checkpoint_at:
            raise SimulatedKill
        if improved:
            save_best(run_dir, epoch=epoch, model=model, val_ade=val_loss, config_hash=current_hash)
        scheduler.step(val_loss)
        save_last(
            run_dir,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            early_stopping=early_stopping,
            config_hash=current_hash,
        )
        if epoch == kill_after:
            raise SimulatedKill
    record.finish("completed")
    return model


def assert_same_weights(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> None:
    """Assert that two state dicts are bit-identical.

    Args:
        a: First state dict.
        b: Second state dict.
    """
    assert a.keys() == b.keys()
    for key in a:
        assert torch.equal(a[key], b[key]), key


def test_resume_after_kill_is_equivalent_to_uninterrupted_training(tmp_path: Path) -> None:
    """4 epochs in one go == 2 epochs, killed, resumed for 2: same weights and history."""
    uninterrupted = run_training(tmp_path / "a", total_epochs=4)
    with pytest.raises(SimulatedKill):
        run_training(tmp_path / "b", total_epochs=4, kill_after=2)
    resumed = run_training(tmp_path / "b", total_epochs=4)

    run_a, run_b = (run_dir_for("main", "gru", 1, tmp_path / name) for name in "ab")
    assert_same_weights(uninterrupted.state_dict(), resumed.state_dict())
    assert (run_b / "history.csv").read_bytes() == (run_a / "history.csv").read_bytes()
    assert_same_weights(
        load_checkpoint(best_checkpoint_path(run_a))["model"],
        load_checkpoint(best_checkpoint_path(run_b))["model"],
    )
    assert load_run(run_b).status == "completed"


def test_resume_drops_history_rows_written_after_the_last_checkpoint(tmp_path: Path) -> None:
    """A kill between the history row and last.pt is repaired: no duplicated row."""
    uninterrupted = run_training(tmp_path / "a", total_epochs=4)
    with pytest.raises(SimulatedKill):
        run_training(tmp_path / "b", total_epochs=4, kill_before_checkpoint_at=3)
    run_b = run_dir_for("main", "gru", 1, tmp_path / "b")
    assert len((run_b / "history.csv").read_text().splitlines()) == 1 + 3
    assert load_checkpoint(last_checkpoint_path(run_b))["epoch"] == 2

    resumed = run_training(tmp_path / "b", total_epochs=4)

    run_a = run_dir_for("main", "gru", 1, tmp_path / "a")
    assert_same_weights(uninterrupted.state_dict(), resumed.state_dict())
    assert (run_b / "history.csv").read_bytes() == (run_a / "history.csv").read_bytes()


def test_best_checkpoint_is_the_best_validation_epoch(tmp_path: Path) -> None:
    """best.pt holds the weights and epoch of the lowest validation value, not the last."""
    model = torch.nn.Linear(2, 1)
    early_stopping = EarlyStopping(patience=5)
    snapshots = {}
    for epoch, val_ade in enumerate([3.0, 1.0, 2.0, 4.0], start=1):
        with torch.no_grad():
            model.weight.add_(1.0)
        snapshots[epoch] = {key: value.clone() for key, value in model.state_dict().items()}
        if early_stopping.step(val_ade, epoch):
            save_best(tmp_path, epoch=epoch, model=model, val_ade=val_ade, config_hash="h")

    best = load_checkpoint(best_checkpoint_path(tmp_path))
    assert (best["epoch"], best["val_ade"]) == (2, 1.0)
    assert_same_weights(best["model"], snapshots[2])


def start_record(runs_root: Path) -> RunRecord:
    """Start run main/gru/seed_1 under a temporary runs root.

    Args:
        runs_root: Root folder of the runs.

    Returns:
        The new run record.
    """
    return RunRecord("main", "gru", 1, gru_config(), runs_root=runs_root)


def touch_last_checkpoint(record: RunRecord) -> None:
    """Create an (empty) last.pt in a run folder.

    Args:
        record: Run whose folder receives the file.
    """
    path = last_checkpoint_path(record.run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def test_state_no_run_folder_starts(tmp_path: Path) -> None:
    """Table row 1: no run folder → start."""
    run_dir = run_dir_for("main", "gru", 1, tmp_path)

    assert resolve_run_state(run_dir, config_hash(gru_config())) == "start"


def test_state_completed_run_is_skipped(tmp_path: Path) -> None:
    """Table row 2: status completed → skip."""
    record = start_record(tmp_path)
    touch_last_checkpoint(record)
    record.finish("completed")

    assert resolve_run_state(record.run_dir, config_hash(gru_config())) == "skip"


@pytest.mark.parametrize("status", ["running", "failed"])
def test_state_unfinished_run_with_last_checkpoint_resumes(tmp_path: Path, status: str) -> None:
    """Table row 3: last.pt exists and status is not completed → resume."""
    record = start_record(tmp_path)
    touch_last_checkpoint(record)
    if status == "failed":
        record.finish("failed")

    assert resolve_run_state(record.run_dir, config_hash(gru_config())) == "resume"


def test_state_run_without_last_checkpoint_restarts(tmp_path: Path) -> None:
    """Table row 4: folder exists but no last.pt (died before epoch 1) → start."""
    record = start_record(tmp_path)

    assert resolve_run_state(record.run_dir, config_hash(gru_config())) == "start"


def test_state_folder_without_meta_starts(tmp_path: Path) -> None:
    """A folder left without meta.json (crash while creating the run) → start."""
    run_dir = run_dir_for("main", "gru", 1, tmp_path)
    run_dir.mkdir(parents=True)

    assert resolve_run_state(run_dir, config_hash(gru_config())) == "start"


@pytest.mark.parametrize("finished", [True, False])
def test_state_different_config_is_a_conflict(tmp_path: Path, finished: bool) -> None:
    """Table row 5: saved hash differs → conflict, even for completed or resumable runs."""
    record = start_record(tmp_path)
    touch_last_checkpoint(record)
    if finished:
        record.finish("completed")

    assert resolve_run_state(record.run_dir, "another-hash") == "conflict"
    assert resolve_run_state(record.run_dir, "another-hash", force=True) == "start"


def test_last_checkpoint_round_trip_in_safe_mode(tmp_path: Path) -> None:
    """last.pt holds every §4.5 item and loads with weights_only=True."""
    model = tiny_model()
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    early_stopping = EarlyStopping(patience=3)
    early_stopping.step(0.5, epoch=1)

    save_last(
        tmp_path,
        epoch=1,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        early_stopping=early_stopping,
        config_hash="abc",
        scaler_ref="cache-123",
    )
    checkpoint = load_checkpoint(last_checkpoint_path(tmp_path))

    assert set(checkpoint) == {
        "kind",
        "epoch",
        "model",
        "optimizer",
        "scheduler",
        "early_stopping",
        "rng",
        "config_hash",
        "scaler_ref",
    }
    assert checkpoint["early_stopping"]["best_epoch"] == 1
    assert checkpoint["scaler_ref"] == "cache-123"


def test_restore_rejects_another_configuration_or_a_best_checkpoint(tmp_path: Path) -> None:
    """Resuming refuses a checkpoint of another config, and best.pt is not resumable."""
    model = tiny_model()
    optimizer = torch.optim.AdamW(model.parameters())
    early_stopping = EarlyStopping(patience=3)
    save_last(
        tmp_path,
        epoch=1,
        model=model,
        optimizer=optimizer,
        scheduler=None,
        early_stopping=early_stopping,
        config_hash="abc",
    )
    save_best(tmp_path, epoch=1, model=model, val_ade=0.5, config_hash="abc")
    states = {"model": model, "optimizer": optimizer, "scheduler": None}

    with pytest.raises(ValueError, match="different configuration"):
        restore_training_state(
            load_checkpoint(last_checkpoint_path(tmp_path)),
            **states,
            early_stopping=early_stopping,
            config_hash="xyz",
        )
    with pytest.raises(ValueError, match="last.pt"):
        restore_training_state(
            load_checkpoint(best_checkpoint_path(tmp_path)),
            **states,
            early_stopping=early_stopping,
            config_hash="abc",
        )


def test_rng_state_round_trip_through_a_checkpoint(tmp_path: Path) -> None:
    """Restoring a saved RNG state reproduces the next Python, NumPy and torch draws."""
    set_seed(3)
    path = tmp_path / "rng.pt"
    torch.save(capture_rng_state(), path)
    expected = (random.random(), float(np.random.rand()), torch.rand(2).tolist())

    set_seed(99)
    restore_rng_state(torch.load(path, weights_only=True))

    assert (random.random(), float(np.random.rand()), torch.rand(2).tolist()) == expected

"""Checkpoints of the networks: ``last.pt`` to resume, ``best.pt`` to evaluate (§4.5, step 0.6).

``last.pt`` is written at the end of every epoch and holds everything needed to continue
training exactly: model, optimizer and scheduler states, the epoch, the early-stopping
state, the RNG states, the config hash and the scaler reference. ``best.pt`` is written
whenever validation ADE improves and holds only what evaluation needs (it is committed to
git, so it stays small). Both are written atomically, with the model weights on the CPU so
that a checkpoint written on MPS or CUDA loads on any machine.

The end of an epoch must follow this order, so that ``last.pt`` always matches the
history::

    improved = early_stopping.step(val_ade, epoch)   # 1. decide is_best
    record.log_epoch(epoch=epoch, ..., is_best=improved)  # 2. history row
    if improved: save_best(...)                      # 3. best.pt
    save_last(...)                                   # 4. last.pt (with the updated state)

A crash between steps 2 and 4 leaves one extra history row, which
:func:`restore_training_state`'s caller removes with ``truncate_csv`` on resume.
"""

from pathlib import Path
from typing import Any, Protocol

import torch

from trajair_forecasting.utils.io import atomic_torch_save
from trajair_forecasting.utils.seed import capture_rng_state, restore_rng_state

CHECKPOINT_DIRNAME = "checkpoints"
"""Name of the checkpoint folder inside a run folder."""

LAST_NAME = "last.pt"
"""File name of the resume checkpoint (local only, not in git)."""

BEST_NAME = "best.pt"
"""File name of the best-validation checkpoint (committed for the networks)."""


class Stateful(Protocol):
    """Anything with ``state_dict`` / ``load_state_dict`` (optimizer, scheduler, early stopping)."""

    def state_dict(self) -> dict[str, Any]:
        """Return the object's state."""
        ...

    def load_state_dict(self, state: dict[str, Any]) -> Any:
        """Restore a state returned by :meth:`state_dict`."""
        ...


def last_checkpoint_path(run_dir: Path) -> Path:
    """Return the path of a run's ``last.pt``.

    Args:
        run_dir: Run folder.

    Returns:
        ``<run_dir>/checkpoints/last.pt``.
    """
    return Path(run_dir) / CHECKPOINT_DIRNAME / LAST_NAME


def best_checkpoint_path(run_dir: Path) -> Path:
    """Return the path of a run's ``best.pt``.

    Args:
        run_dir: Run folder.

    Returns:
        ``<run_dir>/checkpoints/best.pt``.
    """
    return Path(run_dir) / CHECKPOINT_DIRNAME / BEST_NAME


def _cpu_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Return a copy of a model's state dict with every tensor on the CPU.

    Args:
        model: Model to read.

    Returns:
        The state dict, detached and moved to the CPU.
    """
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}


def save_last(
    run_dir: Path,
    *,
    epoch: int,
    model: torch.nn.Module,
    optimizer: Stateful,
    scheduler: Stateful | None,
    early_stopping: Stateful,
    config_hash: str,
    scaler_ref: str | None = None,
) -> Path:
    """Write ``last.pt`` atomically, with everything needed to resume after ``epoch``.

    Args:
        run_dir: Run folder.
        epoch: Last completed epoch.
        model: Network being trained.
        optimizer: Its optimizer.
        scheduler: Its learning-rate scheduler, if any.
        early_stopping: Early-stopping tracker, already updated with ``epoch``.
        config_hash: Hash of the run's configuration.
        scaler_ref: Reference of the scalers used (the data cache fingerprint), if known.

    Returns:
        Path of the written checkpoint.
    """
    path = last_checkpoint_path(run_dir)
    atomic_torch_save(
        {
            "kind": "last",
            "epoch": epoch,
            "model": _cpu_state(model),
            "optimizer": optimizer.state_dict(),
            "scheduler": None if scheduler is None else scheduler.state_dict(),
            "early_stopping": early_stopping.state_dict(),
            "rng": capture_rng_state(),
            "config_hash": config_hash,
            "scaler_ref": scaler_ref,
        },
        path,
    )
    return path


def save_best(
    run_dir: Path,
    *,
    epoch: int,
    model: torch.nn.Module,
    val_ade: float,
    config_hash: str,
    scaler_ref: str | None = None,
) -> Path:
    """Write ``best.pt`` atomically: the weights of the best validation epoch.

    Args:
        run_dir: Run folder.
        epoch: Epoch of the new best validation ADE.
        model: Network being trained.
        val_ade: Validation ADE of that epoch, in km.
        config_hash: Hash of the run's configuration.
        scaler_ref: Reference of the scalers used (the data cache fingerprint), if known.

    Returns:
        Path of the written checkpoint.
    """
    path = best_checkpoint_path(run_dir)
    atomic_torch_save(
        {
            "kind": "best",
            "epoch": epoch,
            "model": _cpu_state(model),
            "val_ade": float(val_ade),
            "config_hash": config_hash,
            "scaler_ref": scaler_ref,
        },
        path,
    )
    return path


def load_checkpoint(path: Path) -> dict[str, Any]:
    """Load a checkpoint on the CPU, in PyTorch's safe ``weights_only`` mode.

    Args:
        path: ``last.pt`` or ``best.pt``.

    Returns:
        The checkpoint dictionary (``kind``, ``epoch``, ``model``, ...).

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    return torch.load(Path(path), map_location="cpu", weights_only=True)


def restore_training_state(
    checkpoint: dict[str, Any],
    *,
    model: torch.nn.Module,
    optimizer: Stateful,
    scheduler: Stateful | None,
    early_stopping: Stateful,
    config_hash: str,
) -> int:
    """Restore a training from a ``last.pt`` checkpoint.

    Loads the model, optimizer, scheduler and early-stopping states and the RNG states.
    The caller then truncates ``history.csv`` to the returned epoch and continues from the
    next one.

    Args:
        checkpoint: A ``last.pt`` dictionary from :func:`load_checkpoint`.
        model: Freshly built network (on its device); receives the saved weights.
        optimizer: Freshly built optimizer of ``model``.
        scheduler: Freshly built scheduler, or ``None`` if the run has none.
        early_stopping: Freshly built early-stopping tracker.
        config_hash: Hash of the current configuration.

    Returns:
        The last completed epoch stored in the checkpoint.

    Raises:
        ValueError: If the checkpoint is not a ``last.pt``, was written for another
            configuration, or its scheduler state does not match ``scheduler``.
    """
    if checkpoint.get("kind") != "last":
        raise ValueError(f"expected a last.pt checkpoint, got kind={checkpoint.get('kind')!r}")
    if checkpoint["config_hash"] != config_hash:
        raise ValueError("the checkpoint was written for a different configuration")
    if (checkpoint["scheduler"] is None) != (scheduler is None):
        raise ValueError("the checkpoint's scheduler state does not match the given scheduler")
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])
    early_stopping.load_state_dict(checkpoint["early_stopping"])
    restore_rng_state(checkpoint["rng"])
    return int(checkpoint["epoch"])

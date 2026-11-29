"""The training loop of the networks (EXECUTION_PLAN step 2.1).

:func:`fit_network` trains any ``torch.nn.Module`` that maps standardised windows
``(B, obs_len, F)`` to offsets ``(B, T, 3)`` (or ``(B, 3T)``) in km:

- the whole training set lives on the device; batches are shuffled index slices;
- MSE on the offsets in km (inputs standardised with ``scaler.json``, targets unscaled);
- AdamW, gradient clipping, linear warmup then ``ReduceLROnPlateau`` on validation ADE
  (:class:`WarmupPlateau`);
- after each epoch, in this order: early stopping (decides ``is_best``), one
  ``history.csv`` row, ``best.pt`` if improved, scheduler step, ``last.pt``; every
  :data:`FIGURE_EVERY` epochs, the figure of the four fixed validation windows;
- resume restores every state from ``last.pt`` and truncates ``history.csv``, so an
  interrupted training ends exactly like an uninterrupted one (on the same device);
- at the end, the best weights are loaded back into the module.

Hooks for later steps: ``checkpoints=False`` and ``figures=False`` (Optuna light runs,
step 2.3), ``epoch_callback`` (Optuna pruning) and ``augment`` (noise ablation, Phase 4).
"""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from trajair_forecasting.config import SchedulerConfig, TrainConfig
from trajair_forecasting.data.windows import WindowSet
from trajair_forecasting.evaluation.metrics import ade, fde, overall_metrics
from trajair_forecasting.registry.checkpoint import (
    best_checkpoint_path,
    last_checkpoint_path,
    load_checkpoint,
    restore_training_state,
    save_best,
    save_last,
)
from trajair_forecasting.training.early_stopping import EarlyStopping
from trajair_forecasting.training.figures import plot_prediction_windows
from trajair_forecasting.utils.io import truncate_csv

HISTORY_COLUMNS: tuple[str, ...] = (
    "epoch",
    "lr",
    "train_loss",
    "val_loss",
    "train_ade",
    "train_fde",
    "val_ade",
    "val_fde",
    "val_ade_horiz",
    "val_err_z",
    "grad_norm",
    "epoch_time_s",
    "is_best",
)
"""Columns of a network's ``history.csv`` (EXECUTION_PLAN §4.4), in order."""

TRAIN_SUBSET_SIZE = 10_000
"""Training windows (fixed, seeded) on which ``train_ade`` / ``train_fde`` are measured."""

FIGURE_EVERY = 5
"""Epochs between two figures of the fixed validation windows."""

PREDICT_BATCH = 4096
"""Batch size used for predictions (no gradients)."""

Augment = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
"""Training-time augmentation: (raw inputs, offsets) of a batch -> new (inputs, offsets)."""

EpochCallback = Callable[[int, dict[str, Any]], None]
"""Called after each epoch with the epoch number and its history row (may raise to stop)."""


class WarmupPlateau:
    """Linear warmup of the learning rate, then ``ReduceLROnPlateau`` on validation ADE.

    During the first ``warmup_epochs`` epochs the learning rate is ``lr × epoch / warmup``
    (it reaches ``lr`` at the last warmup epoch); afterwards the plateau scheduler halves it
    (``plateau_factor``) when validation ADE stops improving for ``plateau_patience`` epochs.
    """

    def __init__(
        self, optimizer: torch.optim.Optimizer, lr: float, config: SchedulerConfig
    ) -> None:
        """Create the scheduler.

        Args:
            optimizer: The optimizer whose learning rate is controlled.
            lr: Peak learning rate.
            config: Warmup length and plateau settings.
        """
        self.optimizer = optimizer
        self.lr = lr
        self.warmup_epochs = config.warmup_epochs
        self.plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=config.plateau_factor, patience=config.plateau_patience
        )

    def start_epoch(self, epoch: int) -> float:
        """Set the learning rate of an epoch (warmup) and return it.

        Args:
            epoch: Epoch number, from 1.

        Returns:
            The learning rate used during the epoch.
        """
        if epoch <= self.warmup_epochs:
            for group in self.optimizer.param_groups:
                group["lr"] = self.lr * epoch / self.warmup_epochs
        return float(self.optimizer.param_groups[0]["lr"])

    def step(self, val_ade: float, epoch: int) -> None:
        """Feed the epoch's validation ADE to the plateau scheduler (from the last warmup epoch).

        Args:
            val_ade: Validation ADE of the epoch, km.
            epoch: Epoch number, from 1.
        """
        if epoch >= self.warmup_epochs:
            self.plateau.step(val_ade)

    def state_dict(self) -> dict[str, Any]:
        """Return the state saved in ``last.pt``."""
        return {"plateau": self.plateau.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore a state returned by :meth:`state_dict`.

        Args:
            state: Saved state.
        """
        self.plateau.load_state_dict(state["plateau"])


@dataclass(frozen=True)
class FitOutcome:
    """Summary of a training, for ``meta.json``.

    Attributes:
        epochs_run: Last epoch trained.
        best_epoch: Epoch of the best validation ADE.
        best_val_ade: Best validation ADE, km.
        stopped_by: ``early_stopping`` or ``max_epochs``.
        train_time_s: Wall-clock training time, summed over interruptions.
    """

    epochs_run: int
    best_epoch: int | None
    best_val_ade: float
    stopped_by: str
    train_time_s: float


def predict_offsets(
    module: torch.nn.Module,
    X: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    n_points: int,
) -> np.ndarray:
    """Predict offsets for raw inputs already on the module's device, in evaluation mode.

    Args:
        module: The network.
        X: Raw inputs ``(N, obs_len, F)`` on the device.
        mean: Per-feature training mean on the device.
        std: Per-feature training standard deviation on the device.
        n_points: Number of predicted points.

    Returns:
        Offsets ``(N, n_points, 3)`` in km, float64, on the CPU.
    """
    was_training = module.training
    module.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, X.shape[0], PREDICT_BATCH):
            batch = (X[start : start + PREDICT_BATCH] - mean) / std
            # to the CPU first: MPS has no float64
            outputs.append(module(batch).reshape(-1, n_points, 3).cpu().double())
    module.train(was_training)
    return torch.cat(outputs).numpy() if outputs else np.zeros((0, n_points, 3))


def fit_network(
    module: torch.nn.Module,
    train: WindowSet,
    val: WindowSet,
    train_config: TrainConfig,
    *,
    x_mean: np.ndarray,
    x_std: np.ndarray,
    device: torch.device,
    record: Any | None = None,
    config_hash: str = "",
    scaler_ref: str | None = None,
    figure_ids: dict[str, str] | None = None,
    feature_names: list[str] | None = None,
    resume: bool = False,
    checkpoints: bool = True,
    figures: bool = True,
    epoch_callback: EpochCallback | None = None,
    augment: Augment | None = None,
) -> FitOutcome:
    """Train a network with early stopping on validation ADE; see the module docstring.

    Args:
        module: Freshly built network (weights initialised); moved to ``device``.
        train: Training windows.
        val: Validation windows (early stopping and monitoring only).
        train_config: Optimiser, batch size, epochs, patience, clipping and schedule.
        x_mean: Per-feature training mean of the inputs.
        x_std: Per-feature training standard deviation of the inputs.
        device: Device to train on.
        record: The run's ``RunRecord`` (history, meta, figures, checkpoints); ``None``
            trains without any file (then ``checkpoints`` and ``figures`` are ignored).
        config_hash: Hash of the run's configuration, stored in the checkpoints.
        scaler_ref: Data fingerprint of the scalers, stored in the checkpoints.
        figure_ids: Validation window ids to draw every :data:`FIGURE_EVERY` epochs.
        feature_names: Input feature names (to draw the observed positions).
        resume: Continue from the run's ``last.pt`` instead of starting at epoch 1.
        checkpoints: Write ``best.pt`` / ``last.pt``.
        figures: Draw the fixed validation windows.
        epoch_callback: Called after each epoch (for example to prune an Optuna trial).
        augment: Training-time augmentation of raw batches (off by default).

    Returns:
        The training summary; the module holds the best weights.

    Raises:
        FloatingPointError: If the training loss becomes NaN or infinite.
        ValueError: If ``resume`` is requested without a record.
    """
    use_files = record is not None
    checkpoints = checkpoints and use_files
    n_points = train.Y.shape[1]
    module.to(device)
    mean = torch.as_tensor(x_mean, dtype=torch.float32, device=device)
    std = torch.as_tensor(x_std, dtype=torch.float32, device=device)
    X_train = torch.from_numpy(train.X).to(device)
    Y_train = torch.from_numpy(train.Y).to(device)
    X_val = torch.from_numpy(val.X).to(device)
    subset = np.sort(
        np.random.default_rng(0).choice(
            len(train), min(TRAIN_SUBSET_SIZE, len(train)), replace=False
        )
    )
    X_subset = X_train[torch.from_numpy(subset).to(device)]
    figure_rows = _figure_rows(val, figure_ids) if figures and use_files else []

    optimizer = torch.optim.AdamW(
        module.parameters(), lr=train_config.lr, weight_decay=train_config.weight_decay
    )
    scheduler = WarmupPlateau(optimizer, train_config.lr, train_config.scheduler)
    stopper = EarlyStopping(train_config.patience)
    start_epoch, train_time = 1, 0.0
    if resume:
        if record is None:
            raise ValueError("resume needs the run's record")
        last_epoch = restore_training_state(
            load_checkpoint(last_checkpoint_path(record.run_dir)),
            model=module,
            optimizer=optimizer,
            scheduler=scheduler,
            early_stopping=stopper,
            config_hash=config_hash,
        )
        truncate_csv(record.history_path, last_epoch)
        start_epoch = last_epoch + 1
        train_time = float(record.meta.get("train_time_s") or 0.0)
    best_state = {k: v.detach().clone() for k, v in module.state_dict().items()}

    epoch = start_epoch - 1
    for epoch in range(start_epoch, train_config.max_epochs + 1):
        if stopper.should_stop:
            epoch -= 1
            break
        started = time.perf_counter()
        lr = scheduler.start_epoch(epoch)
        train_loss, grad_norm = _train_one_epoch(
            module, optimizer, X_train, Y_train, mean, std, train_config, augment
        )
        val_pred = predict_offsets(module, X_val, mean, std, n_points)
        val_metrics = overall_metrics(val_pred, val.Y)
        train_pred = predict_offsets(module, X_subset, mean, std, n_points)
        improved = stopper.step(val_metrics["ade"], epoch)
        epoch_time = time.perf_counter() - started
        train_time += epoch_time
        row = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": train_loss,
            "val_loss": float(np.mean((val_pred - val.Y) ** 2)),
            "train_ade": ade(train_pred, train.Y[subset]),
            "train_fde": fde(train_pred, train.Y[subset]),
            "val_ade": val_metrics["ade"],
            "val_fde": val_metrics["fde"],
            "val_ade_horiz": val_metrics["ade_horiz"],
            "val_err_z": val_metrics["err_z"],
            "grad_norm": grad_norm,
            "epoch_time_s": round(epoch_time, 3),
            "is_best": improved,
        }
        if improved:
            best_state = {k: v.detach().clone() for k, v in module.state_dict().items()}
        if use_files:
            record.log_epoch(**row)
            if improved and checkpoints:
                save_best(
                    record.run_dir,
                    epoch=epoch,
                    model=module,
                    val_ade=val_metrics["ade"],
                    config_hash=config_hash,
                    scaler_ref=scaler_ref,
                )
        scheduler.step(val_metrics["ade"], epoch)
        if checkpoints:
            save_last(
                record.run_dir,
                epoch=epoch,
                model=module,
                optimizer=optimizer,
                scheduler=scheduler,
                early_stopping=stopper,
                config_hash=config_hash,
                scaler_ref=scaler_ref,
            )
        if use_files:
            record.update_meta(
                epochs_run=epoch,
                best_epoch=stopper.best_epoch,
                best_val_ade=stopper.best_value,
                train_time_s=round(train_time, 2),
            )
            if figure_rows and epoch % FIGURE_EVERY == 0:
                fig = plot_prediction_windows(val, figure_rows, val_pred, epoch, feature_names)
                record.save_figure(f"val_windows_epoch_{epoch:03d}", fig)
        if epoch_callback is not None:
            epoch_callback(epoch, row)
        if stopper.should_stop:
            break

    if checkpoints and best_checkpoint_path(record.run_dir).is_file():
        module.load_state_dict(load_checkpoint(best_checkpoint_path(record.run_dir))["model"])
    else:
        module.load_state_dict(best_state)
    return FitOutcome(
        epochs_run=epoch,
        best_epoch=stopper.best_epoch,
        best_val_ade=float(stopper.best_value),
        stopped_by="early_stopping" if stopper.should_stop else "max_epochs",
        train_time_s=round(train_time, 2),
    )


def _train_one_epoch(
    module: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    X: torch.Tensor,
    Y: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    train_config: TrainConfig,
    augment: Augment | None,
) -> tuple[float, float]:
    """Run one pass over the shuffled training windows.

    Args:
        module: The network (switched to training mode).
        optimizer: Its optimizer.
        X: Raw training inputs on the device.
        Y: Training offsets on the device.
        mean: Per-feature training mean on the device.
        std: Per-feature training standard deviation on the device.
        train_config: Batch size and gradient clipping.
        augment: Optional augmentation of raw batches.

    Returns:
        The mean training loss (MSE, km²) and the mean gradient norm before clipping.

    Raises:
        FloatingPointError: If the loss is not finite.
    """
    module.train()
    order = torch.randperm(X.shape[0])  # CPU generator: reproducible and saved in last.pt
    loss_sum = torch.zeros((), device=X.device)
    norms = []
    for batch in order.split(train_config.batch_size):
        batch = batch.to(X.device)
        inputs, targets = X[batch], Y[batch]
        if augment is not None:
            inputs, targets = augment(inputs, targets)
        prediction = module((inputs - mean) / std).reshape(targets.shape)
        loss = torch.nn.functional.mse_loss(prediction, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norms.append(torch.nn.utils.clip_grad_norm_(module.parameters(), train_config.grad_clip))
        optimizer.step()
        loss_sum += loss.detach() * batch.shape[0]
    train_loss = float(loss_sum.item()) / X.shape[0]
    if not math.isfinite(train_loss):
        raise FloatingPointError(f"training loss is {train_loss}")
    return train_loss, float(torch.stack(norms).mean().item())


def _figure_rows(val: WindowSet, figure_ids: dict[str, str] | None) -> list[tuple[str, int]]:
    """Find the rows of the fixed figure windows in the validation set.

    Args:
        val: Validation windows.
        figure_ids: Window id per kind.

    Returns:
        ``(kind, row)`` pairs for the ids present in ``val``.
    """
    if not figure_ids:
        return []
    rows = {window_id: i for i, window_id in enumerate(val.meta["window_id"])}
    return [(kind, rows[window_id]) for kind, window_id in figure_ids.items() if window_id in rows]

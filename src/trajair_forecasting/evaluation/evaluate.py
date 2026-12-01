"""Evaluation path: predictions and ``metrics.json`` of a run (EXECUTION_PLAN 1.4, §4.4).

Every model is evaluated the same way: predict the offsets of a split's windows, turn them
into absolute positions (``p_last + offsets``), write ``predictions/<split>.parquet`` and
compute ``eval/<split>/metrics.json`` with the functions of
:mod:`trajair_forecasting.evaluation.metrics`. The test split is never evaluated here
unless the command line has checked the experiment's test lock (§4.6).

A classical run whose ``model.joblib`` is missing (the file is git-ignored, §4.7, so runs
trained on another machine arrive without it) is **refitted** on its training windows with
its own configuration before being evaluated (EXECUTION_PLAN 3.1, brought forward by step
2.6). Classical fits are deterministic; the refit must reproduce the validation ADE recorded
in the run's ``meta.json``, otherwise nothing is saved and the evaluation fails.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trajair_forecasting.data.cache import load_window_set, prepare_data
from trajair_forecasting.data.download import DEFAULT_DATA_ROOT
from trajair_forecasting.data.windows import WindowSet
from trajair_forecasting.evaluation.metrics import ade_by_horizon, grouped_metrics, overall_metrics
from trajair_forecasting.models import build_model
from trajair_forecasting.models.base import Forecaster, ModelContext
from trajair_forecasting.models.classical import MODEL_FILENAME
from trajair_forecasting.registry.run import RunRecord, prediction_columns

REFIT_TOLERANCE_KM: float = 1e-6
"""Largest accepted gap between a refit's validation ADE and the one recorded by the run."""


def positions_table(ids: np.ndarray, positions: np.ndarray) -> pd.DataFrame:
    """Write positions in the predictions layout.

    Args:
        ids: Window ids ``(N,)``.
        positions: Absolute positions ``(N, T, 3)`` in km.

    Returns:
        ``window_id`` followed by ``x01, y01, z01, …``, float32.
    """
    n, n_points, _ = positions.shape
    table = pd.DataFrame(
        positions.reshape(n, 3 * n_points).astype(np.float32), columns=prediction_columns(n_points)
    )
    table.insert(0, "window_id", ids)
    return table


def compute_metrics(
    predicted: np.ndarray, windows: WindowSet, split: str, checkpoint: str
) -> dict[str, Any]:
    """Compute the content of ``metrics.json`` (schema of EXECUTION_PLAN §4.4).

    Args:
        predicted: Predicted absolute positions ``(N, T, 3)``, aligned with ``windows``.
        windows: The evaluated windows (targets and metadata).
        split: Split name.
        checkpoint: Which state was evaluated (``best`` for networks, ``fitted`` otherwise).

    Returns:
        ``split``, ``checkpoint``, ``n_windows``, ``overall``, ``by_horizon``, ``by_week`` and
        ``by_traffic`` (empty when the traffic flag is undefined).
    """
    ids = windows.meta["window_id"].to_numpy()
    df_pred = positions_table(ids, predicted)
    df_true = positions_table(ids, windows.P_true)
    has_traffic = windows.meta["with_traffic"].notna().all()
    return {
        "split": split,
        "checkpoint": checkpoint,
        "n_windows": len(windows),
        "overall": overall_metrics(predicted, windows.P_true),
        "by_horizon": {"ade": ade_by_horizon(predicted, windows.P_true)},
        "by_week": grouped_metrics(df_pred, df_true, windows.meta, by="week"),
        "by_traffic": (
            grouped_metrics(df_pred, df_true, windows.meta, by="traffic") if has_traffic else {}
        ),
    }


def evaluate_model(
    model: Forecaster, windows: WindowSet, split: str, checkpoint: str
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Predict a split with a fitted model and compute its metrics.

    Args:
        model: Fitted model.
        windows: Windows of the split.
        split: Split name.
        checkpoint: Which state is evaluated (stored in the metrics).

    Returns:
        The metrics and the predictions table (absolute positions).
    """
    offsets = model.predict(windows.X)
    predicted = windows.p_last[:, None, :].astype(np.float64) + offsets
    metrics = compute_metrics(predicted, windows, split, checkpoint)
    table = positions_table(windows.meta["window_id"].to_numpy(), predicted)
    return metrics, table


def evaluate_run(
    record: RunRecord,
    split: str,
    data_root: Path = DEFAULT_DATA_ROOT,
    cache_root: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a completed run on a split and write its predictions and metrics.

    The model is rebuilt and restored by :func:`restore_model`.

    Args:
        record: The run (from ``load_run``).
        split: ``val`` or ``test`` (the caller enforces the test lock).
        data_root: Folder that contains the week folders.
        cache_root: Root of the caches (default: ``<data_root>/cache``).

    Returns:
        The metrics written to ``eval/<split>/metrics.json``.

    Raises:
        ValueError: If the cache does not match the data the run was trained on, or a
            refit does not reproduce the run.
    """
    model, cache_dir = restore_model(record, data_root, cache_root)
    checkpoint = "best" if record.config.model.family == "deep" else "fitted"
    metrics, table = evaluate_model(model, load_window_set(cache_dir, split), split, checkpoint)
    record.write_predictions(split, table)
    record.write_metrics(split, metrics)
    return metrics


def restore_model(
    record: RunRecord,
    data_root: Path = DEFAULT_DATA_ROOT,
    cache_root: Path | None = None,
) -> tuple[Forecaster, Path]:
    """Rebuild a completed run's model in its fitted state.

    The model is built from the run's configuration and restored with ``load`` (for
    networks, ``best.pt``); a classical run without ``model.joblib`` is refitted first
    (:func:`refit_classical`).

    Args:
        record: The run (from ``load_run``).
        data_root: Folder that contains the week folders.
        cache_root: Root of the caches (default: ``<data_root>/cache``).

    Returns:
        The fitted model and the cache folder of the run's data.

    Raises:
        ValueError: If the cache does not match the data the run was trained on, or a
            refit does not reproduce the run.
    """
    config = record.config
    cache_dir, _ = prepare_data(config.data, data_root, cache_root or Path(data_root) / "cache")
    expected = record.meta.get("data_fingerprint")
    if expected is not None and expected != cache_dir.name:
        raise ValueError(
            f"{record.run_dir}: trained on data {expected}, "
            f"but the current data is {cache_dir.name}"
        )
    model = build_model(
        config.model.name, config.model.params, ModelContext.from_cache(cache_dir, config.data)
    )
    if config.model.family == "classical" and not (record.run_dir / MODEL_FILENAME).is_file():
        refit_classical(model, record, cache_dir)
    else:
        model.load(record.run_dir)
    return model, cache_dir


def refit_classical(model: Forecaster, record: RunRecord, cache_dir: Path) -> None:
    """Refit a classical run whose ``model.joblib`` is not available locally, then save it.

    The model is fitted again on the run's training windows (``model`` is already built from
    the run's configuration), and its validation ADE must match the run's recorded
    ``best_val_ade`` within :data:`REFIT_TOLERANCE_KM`. Only then is ``model.joblib`` written
    (it stays local, git-ignored); no tracked file of the run is changed.

    Args:
        model: Unfitted classical model built from the run's configuration.
        record: The completed run.
        cache_dir: Cache folder of the run's data.

    Raises:
        ValueError: If the run has no recorded validation ADE or the refit does not
            reproduce it.
    """
    expected = record.meta.get("best_val_ade")
    if expected is None:
        raise ValueError(f"{record.run_dir}: no recorded validation ADE to check a refit against")
    print(f"refitting {record.run_dir} (model.joblib missing; it stays local, git-ignored)")
    val = load_window_set(cache_dir, "val")
    model.fit(load_window_set(cache_dir, "train"), val, None)
    metrics, _ = evaluate_model(model, val, "val", checkpoint="fitted")
    refit_ade = metrics["overall"]["ade"]
    if abs(refit_ade - expected) > REFIT_TOLERANCE_KM:
        raise ValueError(
            f"{record.run_dir}: the refit gives validation ADE {refit_ade:.6f} km, but the run "
            f"recorded {expected:.6f} km; nothing was saved"
        )
    model.save(record.run_dir)

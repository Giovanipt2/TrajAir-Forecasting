"""Accuracy metrics shared by every model and analysis (EXECUTION_PLAN §3.5, step 0.7).

All functions are pure and work in km. Array functions take predicted and true positions
of shape ``(N, T, 3)`` (``T = 12`` future points, coordinates ``x, y, z``); offsets from
the last observed position give the same values, since both arrays share ``p_last``.
Distances are accumulated in float64, so float32 inputs lose no precision.

- ADE: 3D distance averaged over the ``N`` windows and the ``T`` points.
- FDE: 3D distance at the last point only, averaged over the windows.
- Horizontal ADE: distance in ``(x, y)``, averaged like ADE.
- Vertical error: absolute altitude error ``|dz|``, averaged like ADE.
- ADE by horizon: one ADE per point (10 s, 20 s, ..., 120 s); their mean is the ADE.

Table functions take the ``predictions/<split>.parquet`` layout (``window_id`` followed
by ``x01, y01, z01, ..., x12, y12, z12``) and align predictions and targets by
``window_id``, never by row order.
"""

from typing import Any

import numpy as np
import pandas as pd

from trajair_forecasting.registry.run import prediction_columns

GROUP_COLUMNS: dict[str, str] = {"week": "week", "traffic": "with_traffic"}
"""Window-metadata column used by each grouping of :func:`grouped_metrics`."""

TRAFFIC_LABELS: dict[bool, str] = {False: "alone", True: "with_traffic"}
"""Group names of the traffic grouping, as in ``metrics.json``'s ``by_traffic``."""


def _errors(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Return the per-point position errors, in float64.

    Args:
        pred: Predicted positions, shape ``(N, T, 3)``.
        true: True positions, same shape.

    Returns:
        ``pred - true`` in float64, shape ``(N, T, 3)``.

    Raises:
        ValueError: If the shapes differ, are not ``(N, T, 3)``, or ``N`` or ``T`` is 0.
    """
    pred = np.asarray(pred)
    true = np.asarray(true)
    if pred.shape != true.shape:
        raise ValueError(f"prediction shape {pred.shape} differs from target shape {true.shape}")
    if pred.ndim != 3 or pred.shape[2] != 3 or pred.shape[0] == 0 or pred.shape[1] == 0:
        raise ValueError(f"expected non-empty arrays of shape (N, T, 3), got {pred.shape}")
    return pred.astype(np.float64) - true.astype(np.float64)


def ade(pred: np.ndarray, true: np.ndarray) -> float:
    """Average displacement error: mean 3D distance over all windows and points.

    Args:
        pred: Predicted positions, shape ``(N, T, 3)``, km.
        true: True positions, same shape, km.

    Returns:
        ADE in km.
    """
    return float(np.linalg.norm(_errors(pred, true), axis=-1).mean())


def fde(pred: np.ndarray, true: np.ndarray) -> float:
    """Final displacement error: mean 3D distance at the last point (t + 120 s).

    Args:
        pred: Predicted positions, shape ``(N, T, 3)``, km.
        true: True positions, same shape, km.

    Returns:
        FDE in km.
    """
    return float(np.linalg.norm(_errors(pred, true)[:, -1, :], axis=-1).mean())


def ade_horizontal(pred: np.ndarray, true: np.ndarray) -> float:
    """Horizontal ADE: mean distance in the ``(x, y)`` plane over all windows and points.

    Args:
        pred: Predicted positions, shape ``(N, T, 3)``, km.
        true: True positions, same shape, km.

    Returns:
        Horizontal ADE in km.
    """
    return float(np.linalg.norm(_errors(pred, true)[..., :2], axis=-1).mean())


def err_vertical(pred: np.ndarray, true: np.ndarray) -> float:
    """Vertical error: mean absolute altitude error over all windows and points.

    Args:
        pred: Predicted positions, shape ``(N, T, 3)``, km.
        true: True positions, same shape, km.

    Returns:
        Mean ``|dz|`` in km.
    """
    return float(np.abs(_errors(pred, true)[..., 2]).mean())


def ade_by_horizon(pred: np.ndarray, true: np.ndarray) -> list[float]:
    """ADE at each future point, averaged over the windows.

    Args:
        pred: Predicted positions, shape ``(N, T, 3)``, km.
        true: True positions, same shape, km.

    Returns:
        ``T`` values in km (10 s, 20 s, ..., 120 s); their mean equals :func:`ade`.
    """
    return np.linalg.norm(_errors(pred, true), axis=-1).mean(axis=0).tolist()


def overall_metrics(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    """Compute the ``overall`` block of ``metrics.json``.

    Args:
        pred: Predicted positions, shape ``(N, T, 3)``, km.
        true: True positions, same shape, km.

    Returns:
        ``{"ade", "fde", "ade_horiz", "err_z"}`` in km.
    """
    return {
        "ade": ade(pred, true),
        "fde": fde(pred, true),
        "ade_horiz": ade_horizontal(pred, true),
        "err_z": err_vertical(pred, true),
    }


def positions_from_table(table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Split a predictions-layout table into window ids and a position array.

    Args:
        table: ``window_id`` followed by ``x01, y01, z01, ..., xTT, yTT, zTT``.

    Returns:
        The window ids, shape ``(N,)``, and the positions, shape ``(N, T, 3)``.

    Raises:
        ValueError: If the columns do not follow the predictions layout.
    """
    coords = list(table.columns[1:])
    n_points = len(coords) // 3
    if table.columns[0] != "window_id" or n_points == 0 or coords != prediction_columns(n_points):
        raise ValueError(
            f"expected the columns window_id, x01, y01, z01, ..., got {list(table.columns)[:5]}..."
        )
    positions = table[coords].to_numpy().reshape(len(table), n_points, 3)
    return table["window_id"].to_numpy(), positions


def grouped_metrics(
    df_pred: pd.DataFrame, df_true: pd.DataFrame, meta: pd.DataFrame, by: str
) -> dict[str, dict[str, Any]]:
    """Compute ADE and FDE per group of windows (``by_week`` or ``by_traffic`` blocks).

    Predictions, targets and metadata are aligned by ``window_id``.

    Args:
        df_pred: Predicted positions in the predictions layout.
        df_true: True positions in the same layout, with exactly the same window ids.
        meta: Window metadata with ``window_id`` and the grouping column (``week`` for
            ``by="week"``, the boolean ``with_traffic`` for ``by="traffic"``); it may
            contain other windows.
        by: ``"week"`` or ``"traffic"``.

    Returns:
        ``{group: {"ade": km, "fde": km, "n": windows}}``; weeks are sorted by name, and
        traffic groups are ``"alone"`` then ``"with_traffic"`` (only groups with windows).

    Raises:
        ValueError: If ``by`` is unknown, the window ids are repeated or differ between
            predictions and targets, the metadata lacks a window or the grouping column,
            or a traffic flag is missing.
    """
    if by not in GROUP_COLUMNS:
        raise ValueError(f"by must be one of {list(GROUP_COLUMNS)}, got '{by}'")
    column = GROUP_COLUMNS[by]
    pred_ids, pred = positions_from_table(df_pred)
    true_ids, true = positions_from_table(df_true)
    if len(set(pred_ids)) != len(pred_ids) or len(set(true_ids)) != len(true_ids):
        raise ValueError("window ids must be unique in predictions and targets")
    if set(pred_ids) != set(true_ids):
        raise ValueError(
            f"predictions and targets cover different windows "
            f"({len(set(pred_ids) - set(true_ids))} only predicted, "
            f"{len(set(true_ids) - set(pred_ids))} only in targets)"
        )
    if column not in meta.columns:
        raise ValueError(f"window metadata has no '{column}' column")
    groups = meta.set_index("window_id")[column].reindex(pred_ids)
    if groups.isna().any():
        raise ValueError(
            f"{int(groups.isna().sum())} windows have no '{column}' value in the metadata"
        )

    true = true[pd.Index(true_ids).get_indexer(pred_ids)]
    labels = groups.map(TRAFFIC_LABELS) if by == "traffic" else groups.astype(str)
    if labels.isna().any():
        raise ValueError(f"'{column}' must be a boolean flag")
    order = ["alone", "with_traffic"] if by == "traffic" else sorted(labels.unique())
    result: dict[str, dict[str, Any]] = {}
    for label in order:
        mask = (labels == label).to_numpy()
        if mask.any():
            result[label] = {
                "ade": ade(pred[mask], true[mask]),
                "fde": fde(pred[mask], true[mask]),
                "n": int(mask.sum()),
            }
    return result

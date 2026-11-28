"""Window builder (EXECUTION_PLAN step 1.3, §4.1).

A window is one aircraft at its last observed second ``t``, always inside one contiguous
segment. With ``obs_len`` input steps it uses the positions ``t - obs_len … t`` (the first
input step carries the displacement since ``t - obs_len``) and the future positions
``t + pred_step, …, t + pred_horizon``: ``obs_len + 1 + pred_horizon`` consecutive seconds
(132 s in the main protocol).

Arrays (float32): ``X`` ``(N, obs_len, F)`` input features, ``Y`` ``(N, T, 3)`` offsets
``p(t + j * pred_step) - p(t)`` in km, ``p_last`` ``(N, 3)`` and ``P_true`` ``(N, T, 3)``
absolute positions in km. Window ids are ``"{week}/{source_split}/{scene}/{aircraft_id}/{t}"``,
where ``source_split`` is the official folder (``train`` or ``test``), so that an id does
not depend on the validation draw.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from trajair_forecasting.config import DataConfig
from trajair_forecasting.data.features import PointFeatures


@dataclass(frozen=True)
class WindowSet:
    """The windows of one split, as arrays plus one metadata row per window.

    Attributes:
        X: Input features ``(N, obs_len, F)``, float32.
        Y: Target offsets ``(N, T, 3)`` in km, float32.
        p_last: Last observed positions ``(N, 3)`` in km, float32.
        P_true: True future positions ``(N, T, 3)`` in km, float32.
        meta: One row per window (``window_id``, week, split, scene, aircraft, ``t``,
            ground and traffic information), in the same order as the arrays.
    """

    X: np.ndarray
    Y: np.ndarray
    p_last: np.ndarray
    P_true: np.ndarray
    meta: pd.DataFrame

    def __len__(self) -> int:
        """Return the number of windows."""
        return len(self.meta)


def window_span(config: DataConfig) -> int:
    """Return the number of consecutive seconds a window needs.

    Args:
        config: Data configuration.

    Returns:
        ``obs_len + 1 + pred_horizon`` (132 in the main protocol).
    """
    return config.obs_len + 1 + config.pred_horizon


def n_target_points(config: DataConfig) -> int:
    """Return the number of predicted points per window.

    Args:
        config: Data configuration.

    Returns:
        ``pred_horizon // pred_step`` (12 in the main protocol).
    """
    return config.pred_horizon // config.pred_step


def candidate_windows(features: PointFeatures, config: DataConfig) -> np.ndarray:
    """Return the row index of ``t`` for every window that fits in its segment (skip 1).

    Args:
        features: Per-point arrays.
        config: Data configuration.

    Returns:
        Sorted row indices ``g`` such that rows ``g - obs_len … g + pred_horizon`` all belong
        to the segment of ``g``.
    """
    k, length = features.index_in_segment, features.segment_length
    fits = (k >= config.obs_len) & (k <= length - 1 - config.pred_horizon)
    return np.flatnonzero(fits)


def ground_counts(features: PointFeatures, ends: np.ndarray, config: DataConfig) -> np.ndarray:
    """Count the ground points of each window (D-ground: speed below the threshold).

    Args:
        features: Per-point arrays.
        ends: Row indices of the windows' ``t``.
        config: Data configuration with a ``ground_filter``.

    Returns:
        Number of ground points among the ``window_span`` points of each window (0 when
        the configuration has no ground filter).
    """
    if config.ground_filter is None:
        return np.zeros(len(ends), dtype=np.int64)
    ground = features.speed_mps < config.ground_filter["max_speed_mps"]
    cumulative = np.concatenate([[0], np.cumsum(ground)])
    return cumulative[ends + config.pred_horizon + 1] - cumulative[ends - config.obs_len]


def keep_after_ground_filter(n_ground: np.ndarray, config: DataConfig) -> np.ndarray:
    """Apply the ground rule to windows.

    Args:
        n_ground: Ground points per window (from :func:`ground_counts`).
        config: Data configuration.

    Returns:
        Boolean mask of the windows to keep; rule ``whole_window`` drops a window only if
        all its points are ground.
    """
    if config.ground_filter is None:
        return np.ones(len(n_ground), dtype=bool)
    return n_ground < window_span(config)


def every_skip(
    features: PointFeatures, ends: np.ndarray, config: DataConfig, skip: int
) -> np.ndarray:
    """Keep one window every ``skip`` seconds along each segment.

    The first window of a segment is always kept, then every ``skip``-th one.

    Args:
        features: Per-point arrays.
        ends: Row indices of the windows' ``t``.
        config: Data configuration.
        skip: Seconds between two consecutive kept windows.

    Returns:
        The subset of ``ends``.
    """
    return ends[(features.index_in_segment[ends] - config.obs_len) % skip == 0]


def build_window_set(
    points: pd.DataFrame,
    features: PointFeatures,
    ends: np.ndarray,
    config: DataConfig,
    split: str,
) -> WindowSet:
    """Build the arrays and metadata of a set of windows.

    Args:
        points: Points table (aligned with ``features``).
        features: Per-point arrays.
        ends: Row indices of the windows' ``t`` (already filtered and sub-sampled).
        config: Data configuration.
        split: Split name stored in the metadata (``train``, ``val`` or ``test``).

    Returns:
        The window set, in the order of ``ends``.

    Raises:
        ValueError: If an input feature is not finite (a window crossing a segment start).
    """
    steps = ends[:, None] + np.arange(-config.obs_len + 1, 1)[None, :]
    blocks = []
    for group in config.features:
        if group == "dpos":
            blocks.append(features.displacement[steps])
        elif group == "pos":
            blocks.append(features.position[steps])
        else:
            blocks.append(features.wind[steps])
    if config.neighbor_features:
        nearest = features.nearest[steps]
        present = np.isfinite(nearest[..., 3:4])
        blocks += [np.where(present, nearest, 0.0), present.astype(np.float64)]
    X = np.concatenate(blocks, axis=-1)
    if not np.isfinite(X).all():
        raise ValueError("non-finite input features: a window crosses a segment start")

    future = ends[:, None] + config.pred_step * np.arange(1, n_target_points(config) + 1)[None, :]
    p_last = features.position[ends]
    P_true = features.position[future]
    Y = P_true - p_last[:, None, :]

    n_ground = ground_counts(features, ends, config)
    nearest_km = features.nearest[ends, 3]
    radius = config.traffic_radius_km
    rows = points.iloc[ends]
    source = rows["split"].astype(str).to_numpy()
    meta = pd.DataFrame(
        {
            "window_id": (
                rows["week"].astype(str).to_numpy()
                + "/"
                + source
                + "/"
                + rows["scene"].astype(str).to_numpy()
                + "/"
                + rows["aircraft_id"].astype(str).to_numpy()
                + "/"
                + rows["frame"].astype(str).to_numpy()
            ),
            "week": rows["week"].astype(str).to_numpy(),
            "split": split,
            "source_split": source,
            "scene": rows["scene"].to_numpy(),
            "aircraft_id": rows["aircraft_id"].to_numpy(),
            "segment_id": rows["segment_id"].to_numpy(),
            "t": rows["frame"].to_numpy(),
            "n_ground": n_ground,
            "ground_at_t": (
                features.speed_mps[ends] < config.ground_filter["max_speed_mps"]
                if config.ground_filter is not None
                else np.zeros(len(ends), dtype=bool)
            ),
            "n_other": features.n_other[ends],
            "nearest_km": nearest_km,
            "with_traffic": (
                np.where(np.isfinite(nearest_km), nearest_km < radius, False)
                if radius is not None
                else pd.array([pd.NA] * len(ends), dtype="boolean")
            ),
        }
    )
    return WindowSet(
        X=X.astype(np.float32),
        Y=Y.astype(np.float32),
        p_last=p_last.astype(np.float32),
        P_true=P_true.astype(np.float32),
        meta=meta,
    )

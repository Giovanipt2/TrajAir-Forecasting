"""Per-point quantities used to build windows (EXECUTION_PLAN step 1.3).

Everything here is computed once per point of the table returned by
:func:`~trajair_forecasting.data.loader.load_points` (sorted by track and frame, so the
points of each segment are consecutive rows): position, one-second displacement, wind,
horizontal speed, position in the segment, and the nearest other aircraft present in the
same scene at the same frame.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from trajair_forecasting.config import DataConfig
from trajair_forecasting.data.loader import SEGMENT_KEY

FEATURE_GROUP_COLUMNS: dict[str, tuple[str, ...]] = {
    "dpos": ("dx", "dy", "dz"),
    "pos": ("x", "y", "z"),
    "wind": ("wind_x", "wind_y"),
}
"""Input features of each feature group, in order (km per second, km, m/s)."""

NEIGHBOR_COLUMNS: tuple[str, ...] = ("nb_dx", "nb_dy", "nb_dz", "nb_dist", "nb_present")
"""Nearest-aircraft features (ablation 4): relative position (km), distance (km), presence."""

FRAME_KEY: list[str] = ["week", "split", "scene", "frame"]
"""Columns identifying one second of one scene."""


def feature_names(config: DataConfig) -> list[str]:
    """Return the names of the input features per step, in the order of ``X``'s last axis.

    Args:
        config: Data configuration (``features`` and ``neighbor_features``).

    Returns:
        For example ``["dx", "dy", "dz", "x", "y", "z", "wind_x", "wind_y"]``.
    """
    names = [name for group in config.features for name in FEATURE_GROUP_COLUMNS[group]]
    if config.neighbor_features:
        names += list(NEIGHBOR_COLUMNS)
    return names


@dataclass(frozen=True)
class PointFeatures:
    """Per-point arrays aligned with the rows of the points table.

    Attributes:
        position: Positions ``(P, 3)`` in km, float64.
        displacement: Displacement since the previous second ``(P, 3)``, km; NaN for the
            first point of a segment.
        wind: Wind components ``(P, 2)`` in m/s.
        speed_mps: Horizontal ground speed ``(P,)`` in m/s, from the displacement since the
            previous second (the next second for the first point of a segment).
        index_in_segment: Position of the point in its segment ``(P,)``, from 0.
        segment_length: Number of points of the point's segment ``(P,)``.
        n_other: Number of other aircraft in the same scene at the same frame ``(P,)``.
        nearest: Nearest other aircraft ``(P, 4)``: relative position (other minus own, km)
            and 3D distance (km); NaN when the aircraft is alone.
    """

    position: np.ndarray
    displacement: np.ndarray
    wind: np.ndarray
    speed_mps: np.ndarray
    index_in_segment: np.ndarray
    segment_length: np.ndarray
    n_other: np.ndarray
    nearest: np.ndarray


def compute_point_features(points: pd.DataFrame) -> PointFeatures:
    """Compute the per-point arrays of a points table.

    Args:
        points: Table from ``load_points`` (sorted by track and frame, with ``segment_id``).

    Returns:
        The per-point arrays.

    Raises:
        ValueError: If the points of a segment are not consecutive rows one second apart.
    """
    segments = points.groupby(SEGMENT_KEY, observed=True, sort=False)
    index_in_segment = segments.cumcount().to_numpy()
    segment_length = segments["frame"].transform("size").to_numpy()
    frames = points["frame"].to_numpy()
    starts = index_in_segment == 0
    if not np.all(np.diff(frames)[~starts[1:]] == 1):
        raise ValueError("points must be sorted by segment and frame, one second apart")

    position = points[["x", "y", "z"]].to_numpy(np.float64)
    displacement = np.vstack([np.full((1, 3), np.nan), np.diff(position, axis=0)])
    displacement[starts] = np.nan
    speed = np.hypot(displacement[:, 0], displacement[:, 1]) * 1000
    next_speed = np.append(speed[1:], np.nan)
    speed[starts] = next_speed[starts]
    n_other, nearest = _nearest_other(points, position)
    return PointFeatures(
        position=position,
        displacement=displacement,
        wind=points[["wind_x", "wind_y"]].to_numpy(np.float64),
        speed_mps=speed,
        index_in_segment=index_in_segment,
        segment_length=segment_length,
        n_other=n_other,
        nearest=nearest,
    )


def _nearest_other(points: pd.DataFrame, position: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find, for every point, the other aircraft present at the same frame of the same scene.

    Args:
        points: Points table.
        position: Positions ``(P, 3)`` aligned with ``points``.

    Returns:
        The number of other aircraft ``(P,)`` and the nearest one ``(P, 4)`` (relative
        position and distance, km; NaN when alone).
    """
    frame_rows = points[FRAME_KEY].assign(row=np.arange(len(points)))
    pairs = frame_rows.merge(frame_rows, on=FRAME_KEY, suffixes=("", "_other"))
    own, other = pairs["row"].to_numpy(), pairs["row_other"].to_numpy()
    keep = own != other
    own, other = own[keep], other[keep]
    relative = position[other] - position[own]
    distance = np.linalg.norm(relative, axis=1)

    n_other = np.bincount(own, minlength=len(points))
    nearest = np.full((len(points), 4), np.nan)
    order = np.lexsort((distance, own))  # by point, then by distance
    first = order[np.r_[True, own[order][1:] != own[order][:-1]]] if len(order) else order
    nearest[own[first], :3] = relative[first]
    nearest[own[first], 3] = distance[first]
    return n_other, nearest

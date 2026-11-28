"""Scene loader and contiguous segments (EXECUTION_PLAN step 1.1).

Each processed scene file (``<week>/processed_data/<split>/<scene>.txt``) is a
space-separated text file without header, one line per aircraft and second::

    frame  aircraft_id  x  y  z  wind_x  wind_y

with positions in km (local runway frame) and wind in m/s. :func:`load_points` reads the
requested weeks and splits into one table with the columns of :data:`POINT_COLUMNS`.

Three words are kept apart:

- **scene**: one file;
- **track**: all points of one aircraft in one scene, key ``(week, split, scene,
  aircraft_id)``;
- **segment**: a run of consecutive frames of a track. An aircraft can disappear and
  reappear inside a scene, so a track can have several segments; ``segment_id`` numbers
  them 0, 1, 2, ... in time order. A window (step 1.3) must stay inside one segment, so
  that every observed displacement is a real one-second measurement.

The counts the plans call "tracks" (752 / 363 / 289 / 374 in the four training folders)
are segment counts.
"""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from trajair_forecasting.data.download import DEFAULT_DATA_ROOT, SCENE_SUFFIX, SPLITS, WEEKS

RAW_COLUMNS: tuple[str, ...] = ("frame", "aircraft_id", "x", "y", "z", "wind_x", "wind_y")
"""Columns of a scene file, in order."""

POINT_COLUMNS: tuple[str, ...] = (
    "week",
    "split",
    "scene",
    "aircraft_id",
    "segment_id",
    "frame",
    "x",
    "y",
    "z",
    "wind_x",
    "wind_y",
)
"""Columns of the table returned by :func:`load_points`."""

TRACK_KEY: list[str] = ["week", "split", "scene", "aircraft_id"]
"""Columns identifying a track (one aircraft in one scene)."""

SEGMENT_KEY: list[str] = [*TRACK_KEY, "segment_id"]
"""Columns identifying a contiguous segment."""

FLOAT_COLUMNS: tuple[str, ...] = ("x", "y", "z", "wind_x", "wind_y")
"""Measurement columns, stored as float32 (km and m/s)."""


class DataFormatError(ValueError):
    """Raised when a scene file does not have the expected format."""


def read_scene(path: Path) -> pd.DataFrame:
    """Read one scene file.

    Args:
        path: Scene file.

    Returns:
        The points of the scene with the columns of :data:`RAW_COLUMNS`: ``frame`` and
        ``aircraft_id`` as int64, measurements as float32, in file order.

    Raises:
        DataFormatError: If the file is empty, does not have 7 columns, contains missing
            values or non-integer frames / ids, or repeats a (frame, aircraft) pair.
    """
    path = Path(path)
    try:
        raw = pd.read_csv(path, sep=r"\s+", header=None)
    except pd.errors.EmptyDataError:
        raise DataFormatError(f"{path}: empty scene file") from None
    if raw.shape[1] != len(RAW_COLUMNS):
        raise DataFormatError(f"{path}: expected {len(RAW_COLUMNS)} columns, got {raw.shape[1]}")
    raw.columns = list(RAW_COLUMNS)
    non_numeric = [c for c in RAW_COLUMNS if not pd.api.types.is_numeric_dtype(raw[c])]
    if non_numeric or raw.isna().any().any():
        raise DataFormatError(f"{path}: missing or non-numeric values")
    for column in ("frame", "aircraft_id"):
        if not np.all(np.mod(raw[column].to_numpy(dtype=np.float64), 1) == 0):
            raise DataFormatError(f"{path}: non-integer values in '{column}'")
    scene = raw.astype({"frame": "int64", "aircraft_id": "int64"})
    scene = scene.astype(dict.fromkeys(FLOAT_COLUMNS, "float32"))
    if scene.duplicated(["frame", "aircraft_id"]).any():
        raise DataFormatError(f"{path}: repeated (frame, aircraft_id) pairs")
    return scene


def scene_files(data_root: Path, week: str, split: str) -> list[Path]:
    """List the scene files of one week and split, in numeric scene order.

    Args:
        data_root: Folder that contains the week folders.
        week: Week name, for example ``"7days1"``.
        split: ``"train"`` or ``"test"`` (official split folders).

    Returns:
        The ``<scene>.txt`` files, sorted by scene number.

    Raises:
        FileNotFoundError: If the split folder does not exist.
    """
    folder = Path(data_root) / week / "processed_data" / split
    if not folder.is_dir():
        raise FileNotFoundError(f"scene folder not found: {folder} (run `trajair download-data`)")
    return sorted(folder.glob(f"*{SCENE_SUFFIX}"), key=lambda path: int(path.stem))


def add_segments(points: pd.DataFrame) -> pd.DataFrame:
    """Sort points by track and frame and number the contiguous segments of each track.

    A new segment starts at the first point of a track and after every gap (two
    consecutive points of the same track whose frames differ by more than one).

    Args:
        points: Points with the track key columns and ``frame``.

    Returns:
        A copy sorted by track and frame, with an int64 ``segment_id`` column (0, 1, ...
        within each track).
    """
    ordered = points.sort_values([*TRACK_KEY, "frame"], kind="stable").reset_index(drop=True)
    same_track = (ordered[TRACK_KEY] == ordered[TRACK_KEY].shift()).all(axis=1)
    gap = same_track & (ordered["frame"].diff() != 1)
    ordered["segment_id"] = (
        gap.astype("int64")
        .groupby([ordered[column] for column in TRACK_KEY], observed=True, sort=False)
        .cumsum()
    )
    return ordered


def load_points(
    data_root: Path = DEFAULT_DATA_ROOT,
    weeks: Iterable[str] = WEEKS,
    splits: Iterable[str] = SPLITS,
) -> pd.DataFrame:
    """Load every point of the requested weeks and official splits into one table.

    Args:
        data_root: Folder that contains the week folders.
        weeks: Weeks to load (default: the four project weeks).
        splits: Official split folders to load (default: ``train`` and ``test``).

    Returns:
        One row per (scene, aircraft, second) with the columns of :data:`POINT_COLUMNS`,
        sorted by week, split, scene, aircraft and frame. ``week`` and ``split`` are
        categorical, ``scene``, ``aircraft_id``, ``segment_id`` and ``frame`` int64, and
        the measurements float32.

    Raises:
        FileNotFoundError: If a requested split folder is missing.
        DataFormatError: If a scene file is malformed.
    """
    weeks, splits = list(weeks), list(splits)
    tables = []
    for week in weeks:
        for split in splits:
            for path in scene_files(data_root, week, split):
                scene = read_scene(path)
                scene.insert(0, "scene", int(path.stem))
                scene.insert(0, "split", split)
                scene.insert(0, "week", week)
                tables.append(scene)
    if not tables:
        raise FileNotFoundError(f"no scene files found for weeks {weeks} and splits {splits}")
    points = pd.concat(tables, ignore_index=True)
    points["week"] = pd.Categorical(points["week"], categories=weeks)
    points["split"] = pd.Categorical(points["split"], categories=splits)
    return add_segments(points)[list(POINT_COLUMNS)]


def count_summary(points: pd.DataFrame) -> pd.DataFrame:
    """Count scenes, tracks, segments and points per week and split.

    Args:
        points: Table returned by :func:`load_points`.

    Returns:
        One row per (week, split) with the columns ``scenes``, ``tracks`` (aircraft per
        scene), ``segments`` (contiguous runs; the plans' "tracks"), ``reappearances``
        (``segments - tracks``) and ``points``.
    """
    groups = points.groupby(["week", "split"], observed=True)
    summary = pd.DataFrame(
        {
            "scenes": groups["scene"].nunique(),
            "tracks": groups[["scene", "aircraft_id"]].apply(lambda g: len(g.drop_duplicates())),
            "segments": groups[["scene", "aircraft_id", "segment_id"]].apply(
                lambda g: len(g.drop_duplicates())
            ),
            "points": groups.size(),
        }
    )
    summary["reappearances"] = summary["segments"] - summary["tracks"]
    return summary[["scenes", "tracks", "segments", "reappearances", "points"]]

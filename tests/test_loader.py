"""Tests of the scene loader and contiguous segments (EXECUTION_PLAN step 1.1).

Synthetic scene files mimic the real format (space-separated, no header, CRLF line ends).
The last tests use the real data folder and are skipped on machines without it.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trajair_forecasting.data.download import DEFAULT_DATA_ROOT, check_week
from trajair_forecasting.data.loader import (
    POINT_COLUMNS,
    SEGMENT_KEY,
    DataFormatError,
    count_summary,
    load_points,
    read_scene,
)

REPO_DATA_ROOT = Path(__file__).resolve().parents[1] / DEFAULT_DATA_ROOT
"""The repository's real data folder."""

requires_data = pytest.mark.skipif(
    not all(
        check_week(REPO_DATA_ROOT, week).ok for week in ("7days1", "7days2", "7days3", "7days4")
    ),
    reason="the TrajAir data folder is not available (run `trajair download-data`)",
)
"""Marker that skips a test when the real data folder is missing or incomplete."""


def write_scene(path: Path, rows: list[tuple[float, ...]]) -> Path:
    """Write a synthetic scene file in the real format.

    Args:
        path: Destination file (parent folders are created).
        rows: ``(frame, aircraft_id, x, y, z, wind_x, wind_y)`` tuples.

    Returns:
        The written path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [" ".join(str(value) for value in row) for row in rows]
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode())
    return path


def point(frame: int, aircraft: int, x: float = 0.0) -> tuple[float, ...]:
    """Build one synthetic line.

    Args:
        frame: Frame (second).
        aircraft: Aircraft id.
        x: Position along the runway, km.

    Returns:
        A ``(frame, aircraft_id, x, y, z, wind_x, wind_y)`` tuple.
    """
    return (frame, aircraft, x, 0.002, 0.335, 1.5, -0.5)


def make_week(root: Path, week: str = "7days1") -> None:
    """Write a tiny week: scene 2 (one aircraft with a gap, one without) and scene 10.

    Args:
        root: Data root.
        week: Week name.
    """
    train = root / week / "processed_data" / "train"
    # Aircraft 111: frames 0-2, gap, 5-6 (two segments); aircraft 222: frames 1-3. Interleaved.
    write_scene(
        train / "2.txt",
        [
            point(0, 111),
            point(1, 111),
            point(1, 222),
            point(2, 111),
            point(2, 222),
            point(3, 222),
            point(5, 111),
            point(6, 111),
        ],
    )
    write_scene(train / "10.txt", [point(100, 333), point(101, 333)])
    write_scene(root / week / "processed_data" / "test" / "1.txt", [point(7, 444)])


def test_a_gap_starts_a_new_segment(tmp_path: Path) -> None:
    """An aircraft that disappears and reappears gives two segments; others give one."""
    make_week(tmp_path)

    points = load_points(tmp_path, weeks=["7days1"])

    aircraft_111 = points[points["aircraft_id"] == 111]
    assert aircraft_111["frame"].tolist() == [0, 1, 2, 5, 6]
    assert aircraft_111["segment_id"].tolist() == [0, 0, 0, 1, 1]
    assert set(points.loc[points["aircraft_id"] == 222, "segment_id"]) == {0}


def test_columns_and_dtypes(tmp_path: Path) -> None:
    """The table has the documented columns and dtypes (measurements in float32)."""
    make_week(tmp_path)

    points = load_points(tmp_path, weeks=["7days1"])

    assert list(points.columns) == list(POINT_COLUMNS)
    assert isinstance(points["week"].dtype, pd.CategoricalDtype)
    assert isinstance(points["split"].dtype, pd.CategoricalDtype)
    for column in ("scene", "aircraft_id", "segment_id", "frame"):
        assert points[column].dtype == np.int64
    for column in ("x", "y", "z", "wind_x", "wind_y"):
        assert points[column].dtype == np.float32
    assert points["wind_x"].iloc[0] == pytest.approx(1.5)


def test_segments_never_contain_a_gap(tmp_path: Path) -> None:
    """Inside a segment the frames are strictly consecutive, so a window cannot span a gap."""
    make_week(tmp_path)

    points = load_points(tmp_path, weeks=["7days1"])

    for _, segment in points.groupby(SEGMENT_KEY, observed=True):
        assert (np.diff(segment["frame"].to_numpy()) == 1).all()


def test_rows_sorted_by_scene_number_aircraft_and_frame(tmp_path: Path) -> None:
    """Scenes are in numeric order (2 before 10) and each track is in time order."""
    make_week(tmp_path)

    points = load_points(tmp_path, weeks=["7days1"], splits=["train"])

    assert points["scene"].unique().tolist() == [2, 10]
    assert points["aircraft_id"].unique().tolist() == [111, 222, 333]


def test_count_summary(tmp_path: Path) -> None:
    """Scenes, tracks, segments, reappearances and points are counted per week and split."""
    make_week(tmp_path)

    summary = count_summary(load_points(tmp_path, weeks=["7days1"]))

    train = summary.loc[("7days1", "train")]
    assert train.to_dict() == {
        "scenes": 2,
        "tracks": 3,
        "segments": 4,
        "reappearances": 1,
        "points": 10,
    }
    assert summary.loc[("7days1", "test"), "segments"] == 1


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"", "empty"),
        (b"0 111 1.0 0.0 0.3 0.0\r\n", "columns"),
        (b"0 111 1.0 0.0 0.3 0.0 abc\r\n", "non-numeric"),
        (b"0.5 111 1.0 0.0 0.3 0.0 0.0\r\n", "non-integer"),
        (b"0 111 1.0 0.0 0.3 0.0 0.0\r\n0 111 1.1 0.0 0.3 0.0 0.0\r\n", "repeated"),
    ],
)
def test_malformed_scene_files_raise(tmp_path: Path, content: bytes, message: str) -> None:
    """Empty files, wrong column counts, bad values and duplicates are reported."""
    path = tmp_path / "1.txt"
    path.write_bytes(content)

    with pytest.raises(DataFormatError, match=message):
        read_scene(path)


def test_missing_split_folder_raises(tmp_path: Path) -> None:
    """A week that was not downloaded gives a clear error."""
    with pytest.raises(FileNotFoundError, match="download-data"):
        load_points(tmp_path, weeks=["7days1"])


@requires_data
def test_real_training_folders_match_the_plan_counts() -> None:
    """Scenes 233 / 155 / 115 / 141 and segments 752 / 363 / 289 / 374 (EXECUTION_PLAN 1.1)."""
    summary = count_summary(load_points(REPO_DATA_ROOT, splits=["train"]))

    train = summary.xs("train", level="split")
    assert train["scenes"].tolist() == [233, 155, 115, 141]
    assert train["segments"].tolist() == [752, 363, 289, 374]
    assert train.loc["7days1", "reappearances"] == 161


@requires_data
def test_real_segments_are_contiguous() -> None:
    """Every segment of the real data has consecutive frames."""
    points = load_points(REPO_DATA_ROOT)
    frames = points.groupby(SEGMENT_KEY, observed=True)["frame"]

    assert (frames.max() - frames.min() + 1 == frames.size()).all()

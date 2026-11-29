"""Synthetic TrajAir data shared by the tests (written in the real scene-file format).

The synthetic week (``write_synthetic_week``) has:

- train scenes 1–10: aircraft 100 flies straight at 40 m/s for 200 s;
- train scene 1 also holds aircraft 200, parked 0.5 km from the runway for 200 s (every
  window on the ground), near which aircraft 100 passes;
- train scene 2 also holds aircraft 300, present for 150 s, absent for 50 s, then present
  for 200 s (two segments);
- test scenes 11–13: aircraft 400 flies straight for 180 s.
"""

from pathlib import Path

from trajair_forecasting.config import DataConfig

WEEK = "7days1"
"""Week name of the synthetic data (must be a real week name)."""

WIND = (1.5, -0.5)
"""Constant synthetic wind (m/s)."""

CONFIG = DataConfig(
    weeks=[WEEK],
    obs_len=11,
    pred_horizon=120,
    pred_step=10,
    train_skip=5,
    eval_skip=1,
    val_fraction=0.2,
    split_seed=0,
    features=["dpos", "pos", "wind"],
    ground_filter={"rule": "whole_window", "max_speed_mps": 11.0},
    traffic_radius_km=2.0,
    neighbor_features=False,
)
"""Data configuration of the tests (main protocol, one week, 20 % validation scenes)."""


def flight(
    aircraft: int,
    frames: range,
    start: tuple[float, float, float],
    velocity: tuple[float, float, float],
) -> list[tuple]:
    """Build the lines of an aircraft moving at constant velocity.

    Args:
        aircraft: Aircraft id.
        frames: Frames at which the aircraft is present.
        start: Position at frame 0 (km).
        velocity: Velocity (km per second).

    Returns:
        ``(frame, aircraft, x, y, z, wind_x, wind_y)`` tuples.
    """
    return [
        (
            f,
            aircraft,
            start[0] + velocity[0] * f,
            start[1] + velocity[1] * f,
            start[2] + velocity[2] * f,
            *WIND,
        )
        for f in frames
    ]


def write_scene(path: Path, rows: list[tuple]) -> None:
    """Write a scene file in the real format (space-separated, CRLF, sorted by frame).

    Args:
        path: Destination file.
        rows: Scene lines.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda row: (row[0], row[1]))
    path.write_bytes(
        "".join(
            " ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in row) + "\r\n"
            for row in rows
        ).encode()
    )


def write_synthetic_week(root: Path) -> Path:
    """Write the synthetic week described in the module docstring.

    Args:
        root: Data root to create (it receives ``7days1/processed_data/...``).

    Returns:
        The data root.
    """
    train = root / WEEK / "processed_data" / "train"
    test = root / WEEK / "processed_data" / "test"
    for scene in range(1, 11):
        rows = flight(100, range(200), (-3.0, 0.1 * scene, 0.6), (0.04, 0.0, 0.0005))
        if scene == 1:
            rows += flight(200, range(200), (0.5, 0.0, 0.335), (0.0, 0.0, 0.0))
        if scene == 2:
            rows += flight(
                300, [*range(150), *range(200, 400)], (2.0, 1.0, 0.5), (-0.035, 0.0, 0.0)
            )
        write_scene(train / f"{scene}.txt", rows)
    for scene in range(11, 14):
        write_scene(
            test / f"{scene}.txt", flight(400, range(180), (3.0, -0.2, 0.7), (-0.04, 0.0, -0.001))
        )
    return root

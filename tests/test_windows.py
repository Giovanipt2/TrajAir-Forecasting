"""Tests of the window builder, validation split, scalers and cache (EXECUTION_PLAN 1.3).

They run on a small synthetic week written in the real file format:

- train scenes 1–10: aircraft 100 flies straight at 40 m/s for 200 s;
- train scene 1 also holds aircraft 200, parked 0.5 km from the runway for 200 s (every
  window on the ground), near which aircraft 100 passes;
- train scene 2 also holds aircraft 300, present for 150 s, absent for 50 s, then present
  for 200 s (two segments);
- test scenes 11–13: aircraft 400 flies straight for 180 s.
"""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trajair_forecasting.config import ConfigError, DataConfig
from trajair_forecasting.data.cache import (
    build_cache,
    data_fingerprint,
    load_json,
    load_window_set,
    prepare_data,
)
from trajair_forecasting.data.splits import choose_validation_split, draw_validation_scenes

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


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    """Write the synthetic week described in the module docstring.

    Args:
        tmp_path: Pytest temporary folder.

    Returns:
        The data root.
    """
    root = tmp_path / "data"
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


def build(data_root: Path, config: DataConfig = CONFIG) -> Path:
    """Build the cache of the synthetic data (any validation draw is accepted).

    Args:
        data_root: Synthetic data root.
        config: Data configuration.

    Returns:
        The cache folder.
    """
    return build_cache(config, data_root, data_root.parent / "cache", tolerance=1.0)


def test_shapes_and_dtypes(data_root: Path) -> None:
    """Arrays have the documented shapes, float32, one metadata row per window."""
    cache = build(data_root)

    for split in ("train", "val", "test"):
        windows = load_window_set(cache, split)
        n = len(windows)
        assert n > 0
        assert windows.X.shape == (n, 11, 8)
        assert windows.Y.shape == (n, 12, 3)
        assert windows.p_last.shape == (n, 3)
        assert windows.P_true.shape == (n, 12, 3)
        assert {a.dtype for a in (windows.X, windows.Y, windows.p_last, windows.P_true)} == {
            np.dtype("float32")
        }
        assert (windows.meta["split"] == split).all()


def test_offsets_reconstruct_the_true_positions(data_root: Path) -> None:
    """``p_last + Y == P_true``, and ``P_true`` holds the positions at t + 10 s, …, t + 120 s."""
    windows = load_window_set(build(data_root), "test")

    np.testing.assert_allclose(windows.p_last[:, None, :] + windows.Y, windows.P_true, atol=1e-6)
    first = windows.meta.iloc[0]
    expected = np.array(
        [[3.0 - 0.04 * f, -0.2, 0.7 - 0.001 * f] for f in first["t"] + 10 * np.arange(1, 13)]
    )
    np.testing.assert_allclose(windows.P_true[0], expected, atol=1e-5)


def test_input_features_are_displacement_position_and_wind(data_root: Path) -> None:
    """Each step holds (dx, dy, dz) since the previous second, (x, y, z) and the wind."""
    windows = load_window_set(build(data_root), "test")
    first = windows.meta.iloc[0]

    np.testing.assert_allclose(
        windows.X[0, :, :3], np.tile([-0.04, 0.0, -0.001], (11, 1)), atol=1e-5
    )
    np.testing.assert_allclose(windows.X[0, -1, 3:6], windows.p_last[0])
    np.testing.assert_allclose(windows.X[0, 0, 3], 3.0 - 0.04 * (first["t"] - 10), atol=1e-5)
    np.testing.assert_allclose(windows.X[0, :, 6:], np.tile(WIND, (11, 1)))


def test_windows_never_cross_a_segment(data_root: Path) -> None:
    """Aircraft 300 (150 s, gap, 200 s) gives 19 + 69 windows at skip 1, none across the gap."""
    cache = build(data_root)
    windows = pd.concat([load_window_set(cache, s).meta for s in ("train", "val")])
    aircraft_300 = windows[windows["aircraft_id"] == 300]

    t_first = aircraft_300.loc[aircraft_300["segment_id"] == 0, "t"]
    t_second = aircraft_300.loc[aircraft_300["segment_id"] == 1, "t"]
    assert t_first.min() >= 11 and t_first.max() <= 149 - 120
    assert t_second.min() >= 200 + 11 and t_second.max() <= 399 - 120
    if (aircraft_300["split"] == "val").any():
        assert len(t_first) == 150 - 131 and len(t_second) == 200 - 131


def test_no_scene_in_both_train_and_val(data_root: Path) -> None:
    """Validation receives whole train-folder scenes; test windows come from the test folder."""
    cache = build(data_root)
    scenes = {s: set(load_window_set(cache, s).meta["scene"]) for s in ("train", "val", "test")}

    assert scenes["train"].isdisjoint(scenes["val"])
    assert len(scenes["val"]) == 2  # 20 % of 10 train scenes
    assert scenes["test"] == {11, 12, 13}
    assert set(load_window_set(cache, "test").meta["source_split"]) == {"test"}


def test_skips(data_root: Path) -> None:
    """Training windows are 5 s apart along a segment; validation and test windows 1 s."""
    cache = build(data_root)

    def gaps(split: str) -> set[int]:
        """Return the distinct gaps between consecutive window times of each segment."""
        meta = load_window_set(cache, split).meta
        keys = ["scene", "aircraft_id", "segment_id"]
        return set(meta.sort_values([*keys, "t"]).groupby(keys)["t"].diff().dropna().astype(int))

    assert gaps("train") == {5}
    assert gaps("val") == {1}
    assert gaps("test") == {1}


def test_ground_filter_drops_parked_aircraft_only(data_root: Path) -> None:
    """The parked aircraft 200 has no window; with no filter it has 69 at skip 1."""
    cache = build(data_root)
    all_meta = pd.concat([load_window_set(cache, s).meta for s in ("train", "val", "test")])
    assert 200 not in set(all_meta["aircraft_id"])
    assert (all_meta["n_ground"] == 0).all()

    unfiltered = build(data_root, dataclasses.replace(CONFIG, ground_filter=None, train_skip=1))
    meta = pd.concat([load_window_set(unfiltered, s).meta for s in ("train", "val")])
    assert (meta["aircraft_id"] == 200).sum() == 200 - 131


def test_traffic_flags_follow_the_nearest_distance(data_root: Path) -> None:
    """``with_traffic`` = nearest other aircraft within 2 km; alone means no neighbour."""
    cache = build(data_root)
    meta = pd.concat([load_window_set(cache, s).meta for s in ("train", "val", "test")])

    expected = meta["nearest_km"].fillna(np.inf) < 2.0
    assert (meta["with_traffic"].astype(bool) == expected).all()
    assert meta.loc[meta["n_other"] == 0, "nearest_km"].isna().all()
    near_parked = meta[(meta["scene"] == 1) & (meta["aircraft_id"] == 100)]
    assert near_parked["with_traffic"].any() and (near_parked["n_other"] == 1).all()


def test_neighbor_features(data_root: Path) -> None:
    """With neighbour features, 13 features per step: relative position, distance, flag."""
    cache = build(data_root, dataclasses.replace(CONFIG, neighbor_features=True))
    meta_train = load_window_set(cache, "train").meta
    windows = load_window_set(cache, "train")

    assert windows.X.shape[2] == 13
    assert load_json(cache, "scaler")["features"][-5:] == [
        "nb_dx",
        "nb_dy",
        "nb_dz",
        "nb_dist",
        "nb_present",
    ]
    alone = (meta_train["n_other"] == 0).to_numpy()
    assert (windows.X[alone][..., 8:] == 0).all()
    if (~alone).any():
        last = windows.X[~alone][:, -1]
        np.testing.assert_allclose(np.linalg.norm(last[:, 8:11], axis=1), last[:, 11], rtol=1e-5)
        assert (last[:, 12] == 1).all()


def test_window_ids(data_root: Path) -> None:
    """Ids are ``week/official_folder/scene/aircraft/t`` and unique."""
    cache = build(data_root)
    for split in ("train", "val", "test"):
        meta = load_window_set(cache, split).meta
        assert meta["window_id"].is_unique
        row = meta.iloc[0]
        assert (
            row["window_id"]
            == f"{row['week']}/{row['source_split']}/{row['scene']}/{row['aircraft_id']}/{row['t']}"
        )


def test_scaler_uses_training_windows_only(data_root: Path) -> None:
    """The scaler equals the statistics of the training windows, not of train + validation."""
    cache = build(data_root)
    scaler = load_json(cache, "scaler")
    train, val = load_window_set(cache, "train"), load_window_set(cache, "val")

    np.testing.assert_allclose(
        scaler["x_mean"], train.X.astype(np.float64).mean(axis=(0, 1)), rtol=1e-6
    )
    y_std = train.Y.astype(np.float64).std(axis=0)
    np.testing.assert_allclose(scaler["y_std"], np.where(y_std > 0, y_std, 1.0), rtol=1e-6)
    both = np.concatenate([train.X, val.X]).astype(np.float64).mean(axis=(0, 1))
    assert not np.allclose(scaler["x_mean"], both)
    assert np.array(scaler["y_mean"]).shape == (12, 3)


def test_fingerprint_is_stable_and_follows_config_and_files(data_root: Path) -> None:
    """Same config and files give the same fingerprint; any change gives a new one."""
    reference = data_fingerprint(CONFIG, data_root)

    assert data_fingerprint(CONFIG, data_root) == reference
    assert data_fingerprint(dataclasses.replace(CONFIG, train_skip=3), data_root) != reference
    scene = data_root / WEEK / "processed_data" / "test" / "11.txt"
    scene.write_bytes(scene.read_bytes() + b"180 400 0.0 0.0 0.0 0.0 0.0\r\n")
    assert data_fingerprint(CONFIG, data_root) != reference


def test_prepare_data_reuses_an_existing_cache(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second call finds the cache; ``force`` rebuilds it."""
    monkeypatch.setattr("trajair_forecasting.data.splits.VAL_SHARE_TOLERANCE", 1.0)
    cache_root = data_root.parent / "cache"
    first = build(data_root)

    cache, built = prepare_data(CONFIG, data_root, cache_root)
    assert (cache, built) == (first, False)
    assert cache.name == data_fingerprint(CONFIG, data_root)
    summary = json.loads((cache / "summary.json").read_text())
    assert summary["windows"]["test"]["all"] == len(load_window_set(cache, "test"))
    assert set(load_json(cache, "figure_windows")) == {
        "straight",
        "turning",
        "climbing",
        "descending",
    }
    assert not any(p.name.startswith(".tmp-") for p in cache_root.iterdir())


def test_validation_draw_is_redrawn_until_shares_are_close() -> None:
    """Draws whose window share is off are replaced by the next seed until one fits."""
    sizes = [50] * 5 + [10] * 5  # 2 of 10 scenes: 20 % only with one large and one small scene
    scene_windows = pd.DataFrame(
        {"week": ["7days1"] * 10, "scene": range(1, 11), "n_windows": sizes}
    )

    split = choose_validation_split(scene_windows, fraction=0.2, seed=0, tolerance=0.03)

    def share(seed: int) -> float:
        """Return the validation window share of the draw made with ``seed``."""
        chosen = draw_validation_scenes(scene_windows, 0.2, seed)
        return (
            sum(n for s, n in zip(range(1, 11), sizes, strict=True) if ("7days1", s) in chosen)
            / 300
        )

    assert abs(split.window_share["7days1"] - 0.2) <= 0.03
    assert split.attempts == split.seed + 1
    assert all(abs(share(seed) - 0.2) > 0.03 for seed in range(split.seed))
    assert split.window_share["7days1"] == pytest.approx(share(split.seed))
    impossible = scene_windows.assign(n_windows=[1000] + [10] * 9)  # 2 scenes: ~2 % or ~93 %
    with pytest.raises(RuntimeError, match="no validation draw"):
        choose_validation_split(impossible, fraction=0.2, seed=0, tolerance=0.05, max_attempts=20)


def test_invalid_ground_filter_raises() -> None:
    """A misspelt ground rule or key is rejected by the data configuration."""
    with pytest.raises(ConfigError, match="ground_filter"):
        dataclasses.replace(CONFIG, ground_filter={"rule": "whole", "max_speed_mps": 11.0})
    with pytest.raises(ConfigError, match="ground_filter"):
        dataclasses.replace(CONFIG, ground_filter={"rule": "whole_window", "speed": 11.0})

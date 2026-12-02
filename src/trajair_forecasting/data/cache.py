"""Window cache: build once the arrays every model uses (EXECUTION_PLAN step 1.3).

``prepare_data`` turns the scene files and a :class:`~trajair_forecasting.config.DataConfig`
into ``data/cache/<fingerprint>/``::

    train.npz  val.npz  test.npz      X, Y, p_last, P_true (float32, raw units)
    meta_train.parquet  meta_val.parquet  meta_test.parquet
    scaler.json                       mean / std of the inputs (per feature) and targets (info)
    figure_windows.json               4 fixed validation windows for the per-epoch figures
    summary.json                      counts, validation draw, configuration

The fingerprint hashes the data configuration, the list and size of the source files and
:data:`CACHE_VERSION`; any change gives a new folder, and an existing folder is reused.
Arrays are stored unscaled; models standardise the inputs with ``scaler.json``, computed on
the training windows only (targets stay in km: EXECUTION_PLAN Appendix D). The folder is
written under a temporary name and renamed when complete, so a crash never leaves a partial
cache.
"""

import hashlib
import json
import os
import shutil
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trajair_forecasting.config import DataConfig
from trajair_forecasting.data import splits
from trajair_forecasting.data.download import DEFAULT_DATA_ROOT, SPLITS
from trajair_forecasting.data.features import PointFeatures, compute_point_features, feature_names
from trajair_forecasting.data.loader import load_points, scene_files
from trajair_forecasting.data.splits import choose_validation_split
from trajair_forecasting.data.windows import (
    WindowSet,
    build_window_set,
    candidate_windows,
    every_skip,
    ground_counts,
    keep_after_ground_filter,
)
from trajair_forecasting.utils.io import atomic_write_json

CACHE_VERSION = 1
"""Version of the cache layout and window-building code; bump it to invalidate old caches."""

DEFAULT_CACHE_ROOT = DEFAULT_DATA_ROOT / "cache"
"""Root of all caches, relative to the working directory (the repository)."""

CACHE_SPLITS: tuple[str, ...] = ("train", "val", "test")
"""Splits stored in a cache."""

FIGURE_WINDOW_KINDS: tuple[str, ...] = ("straight", "turning", "climbing", "descending")
"""The four fixed validation windows drawn every few epochs."""


def source_files(data_root: Path, weeks: list[str]) -> list[tuple[str, int]]:
    """List the scene files of the requested weeks with their sizes.

    Args:
        data_root: Folder that contains the week folders.
        weeks: Weeks of the data configuration.

    Returns:
        ``(path relative to data_root, size in bytes)`` pairs, in a fixed order.
    """
    files = []
    for week in weeks:
        for split in SPLITS:
            for path in scene_files(data_root, week, split):
                files.append((path.relative_to(data_root).as_posix(), path.stat().st_size))
    return files


def data_fingerprint(config: DataConfig, data_root: Path = DEFAULT_DATA_ROOT) -> str:
    """Return the fingerprint of the windows a configuration produces from a data folder.

    Args:
        config: Data configuration.
        data_root: Folder that contains the week folders.

    Returns:
        16 hexadecimal characters (SHA-256 of the configuration, the source files and the
        cache version).
    """
    payload = {
        "cache_version": CACHE_VERSION,
        "data": asdict(config),
        "files": source_files(Path(data_root), config.weeks),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def compute_scaler(train: WindowSet, names: list[str]) -> dict[str, Any]:
    """Compute the standardisation statistics from the training windows only.

    Args:
        train: Training windows.
        names: Input feature names (last axis of ``X``).

    Returns:
        ``features``, ``x_mean`` / ``x_std`` (one value per input feature, over windows and
        steps) and ``y_mean`` / ``y_std`` (one value per output coordinate, shape ``(T, 3)``).
        A zero standard deviation is replaced by 1.
    """
    x = train.X.astype(np.float64)
    y = train.Y.astype(np.float64)
    x_std = x.std(axis=(0, 1))
    y_std = y.std(axis=0)
    return {
        "features": names,
        "x_mean": x.mean(axis=(0, 1)).tolist(),
        "x_std": np.where(x_std > 0, x_std, 1.0).tolist(),
        "y_mean": y.mean(axis=0).tolist(),
        "y_std": np.where(y_std > 0, y_std, 1.0).tolist(),
    }


def select_figure_windows(
    features: PointFeatures, ends: np.ndarray, ids: np.ndarray, config: DataConfig
) -> dict[str, str]:
    """Pick the four fixed validation windows of the per-epoch figures, by rule.

    Among airborne windows (speed at ``t`` above 20 m/s), with the heading change between
    the velocity at ``t`` and the velocity at ``t + pred_horizon`` and the altitude change
    over the horizon:

    - ``straight``: smallest heading change among windows whose altitude changes by less
      than 30 m;
    - ``turning``: heading change closest to its 99th percentile;
    - ``climbing`` / ``descending``: altitude change closest to its 99th / 1st percentile.

    Percentiles rather than extremes avoid picking a data glitch. Ties are broken by
    window id, and the four windows are distinct.

    Args:
        features: Per-point arrays.
        ends: Row indices of the validation windows' ``t``.
        ids: Their window ids.
        config: Data configuration.

    Returns:
        ``{kind: window_id}`` for the four kinds.

    Raises:
        ValueError: If there are not enough airborne validation windows.
    """
    horizon = config.pred_horizon
    v_start = features.displacement[ends, :2]
    end_points = ends + horizon
    v_end = features.position[end_points, :2] - features.position[end_points - 1, :2]
    angle = np.abs(
        np.angle(
            np.exp(
                1j
                * (np.arctan2(v_end[:, 1], v_end[:, 0]) - np.arctan2(v_start[:, 1], v_start[:, 0]))
            )
        )
    )
    climb = features.position[end_points, 2] - features.position[ends, 2]
    airborne = features.speed_mps[ends] > 20
    return pick_windows_by_rule(ids, angle, climb, airborne)


def pick_windows_by_rule(
    ids: np.ndarray, angle: np.ndarray, climb: np.ndarray, airborne: np.ndarray
) -> dict[str, str]:
    """Pick a straight, a turning, a climbing and a descending window (the rule above).

    Shared by the per-epoch figures (validation, :func:`select_figure_windows`) and the
    report's qualitative flights (test, :mod:`trajair_forecasting.viz.plots`).

    Args:
        ids: Window ids.
        angle: Heading change over the horizon (rad, absolute).
        climb: Altitude change over the horizon (km).
        airborne: Whether the window is airborne at ``t`` (speed above 20 m/s).

    Returns:
        ``{kind: window_id}`` for :data:`FIGURE_WINDOW_KINDS`, four distinct windows.

    Raises:
        ValueError: If there are fewer airborne windows than kinds.
    """
    order = np.argsort(ids)
    table = pd.DataFrame({"id": ids, "angle": angle, "climb": climb, "airborne": airborne}).iloc[
        order
    ]
    table = table[table["airborne"]]
    if len(table) < len(FIGURE_WINDOW_KINDS):
        raise ValueError("not enough airborne windows to pick the figure windows")

    chosen: dict[str, str] = {}

    def pick(kind: str, score: pd.Series) -> None:
        """Record the window with the smallest score that is not chosen yet."""
        candidates = score[~table.loc[score.index, "id"].isin(chosen.values())]
        chosen[kind] = str(table.loc[candidates.idxmin(), "id"])

    level = table[(table["climb"].abs() < 0.03)]
    pick("straight", (level if len(level) else table)["angle"])
    pick("turning", (table["angle"] - table["angle"].quantile(0.99)).abs())
    pick("climbing", (table["climb"] - table["climb"].quantile(0.99)).abs())
    pick("descending", (table["climb"] - table["climb"].quantile(0.01)).abs())
    return chosen


def build_cache(
    config: DataConfig,
    data_root: Path = DEFAULT_DATA_ROOT,
    cache_root: Path = DEFAULT_CACHE_ROOT,
    tolerance: float | None = None,
) -> Path:
    """Build the window cache of a data configuration (replacing an existing one).

    Args:
        config: Data configuration.
        data_root: Folder that contains the week folders.
        cache_root: Root folder of the caches.
        tolerance: Accepted gap between each week's validation window share and
            ``val_fraction``; defaults to ``splits.VAL_SHARE_TOLERANCE``.

    Returns:
        The cache folder ``<cache_root>/<fingerprint>``.
    """
    data_root, cache_root = Path(data_root), Path(cache_root)
    fingerprint = data_fingerprint(config, data_root)
    points = load_points(data_root, weeks=config.weeks)
    features = compute_point_features(points)

    ends = candidate_windows(features, config)
    kept_mask = keep_after_ground_filter(ground_counts(features, ends, config), config)
    source = points["split"].astype(str).to_numpy()
    week = points["week"].astype(str).to_numpy()
    scene = points["scene"].to_numpy()
    dropped = pd.DataFrame({"week": week[ends], "split": source[ends], "dropped": ~kept_mask})
    kept = ends[kept_mask]
    eval_kept = every_skip(features, kept, config, config.eval_skip)

    train_scenes = points.loc[points["split"] == "train", ["week", "scene"]].drop_duplicates()
    train_scenes = train_scenes.astype({"week": str})
    counts = pd.DataFrame({"week": week[eval_kept], "scene": scene[eval_kept]})
    counts = counts[source[eval_kept] == "train"].value_counts().rename("n_windows").reset_index()
    scene_windows = train_scenes.merge(counts, on=["week", "scene"], how="left").fillna(
        {"n_windows": 0}
    )
    if tolerance is None:
        tolerance = splits.VAL_SHARE_TOLERANCE
    split = choose_validation_split(
        scene_windows, config.val_fraction, config.split_seed, tolerance
    )

    in_val = pd.MultiIndex.from_arrays([week, scene]).isin(list(split.scenes))
    in_train_folder = source == "train"
    selections = {
        "train": every_skip(
            features, kept[in_train_folder[kept] & ~in_val[kept]], config, config.train_skip
        ),
        "val": eval_kept[in_val[eval_kept]],
        "test": eval_kept[~in_train_folder[eval_kept]],
    }
    sets = {
        name: build_window_set(points, features, rows, config, name)
        for name, rows in selections.items()
    }
    names = feature_names(config)

    cache_root.mkdir(parents=True, exist_ok=True)
    tmp = cache_root / f".tmp-{fingerprint}-{uuid.uuid4().hex}"
    tmp.mkdir()
    try:
        for name, window_set in sets.items():
            np.savez(
                tmp / f"{name}.npz",
                X=window_set.X,
                Y=window_set.Y,
                p_last=window_set.p_last,
                P_true=window_set.P_true,
            )
            window_set.meta.to_parquet(tmp / f"meta_{name}.parquet", index=False)
        atomic_write_json(tmp / "scaler.json", compute_scaler(sets["train"], names))
        figure_ids = select_figure_windows(
            features, selections["val"], sets["val"].meta["window_id"].to_numpy(), config
        )
        atomic_write_json(tmp / "figure_windows.json", figure_ids)
        atomic_write_json(
            tmp / "summary.json",
            _summary(config, fingerprint, sets, dropped, split, names),
        )
        final = cache_root / fingerprint
        if final.exists():
            shutil.rmtree(final)
        os.replace(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return final


def _summary(
    config: DataConfig,
    fingerprint: str,
    sets: dict[str, WindowSet],
    dropped: pd.DataFrame,
    split: Any,
    names: list[str],
) -> dict[str, Any]:
    """Assemble the content of ``summary.json``.

    Args:
        config: Data configuration.
        fingerprint: Cache fingerprint.
        sets: The three window sets.
        dropped: Candidate windows (skip 1) with ``week``, official ``split`` and whether
            the ground rule dropped them.
        split: The accepted :class:`~trajair_forecasting.data.splits.ValidationSplit`.
        names: Input feature names.

    Returns:
        A JSON-serialisable mapping.
    """
    windows = {
        name: {str(k): int(v) for k, v in s.meta["week"].value_counts().sort_index().items()}
        for name, s in sets.items()
    }
    for counts in windows.values():
        counts["all"] = sum(counts.values())
    ground = dropped.groupby(["split", "week"])["dropped"].agg(["sum", "size"])
    return {
        "fingerprint": fingerprint,
        "cache_version": CACHE_VERSION,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "data_config": asdict(config),
        "features": names,
        "shapes": {name: {"X": list(s.X.shape), "Y": list(s.Y.shape)} for name, s in sets.items()},
        "windows": windows,
        "ground_filter_dropped": {
            f"{source}/{week}": {"dropped": int(row["sum"]), "candidates": int(row["size"])}
            for (source, week), row in ground.iterrows()
        },
        "validation": {
            "seed_used": split.seed,
            "attempts": split.attempts,
            "window_share": split.window_share,
            "scenes": sorted(f"{w}/{s}" for w, s in split.scenes),
        },
    }


def prepare_data(
    config: DataConfig,
    data_root: Path = DEFAULT_DATA_ROOT,
    cache_root: Path = DEFAULT_CACHE_ROOT,
    force: bool = False,
) -> tuple[Path, bool]:
    """Return the cache of a data configuration, building it only if needed.

    Args:
        config: Data configuration.
        data_root: Folder that contains the week folders.
        cache_root: Root folder of the caches.
        force: Rebuild even if a complete cache already exists.

    Returns:
        The cache folder and whether it was built now.
    """
    final = Path(cache_root) / data_fingerprint(config, data_root)
    if not force and (final / "summary.json").is_file():
        return final, False
    return build_cache(config, data_root, cache_root), True


def load_window_set(cache_dir: Path, split: str) -> WindowSet:
    """Load the windows of one split from a cache folder.

    Args:
        cache_dir: Cache folder.
        split: ``train``, ``val`` or ``test``.

    Returns:
        The window set.

    Raises:
        ValueError: If ``split`` is unknown.
    """
    if split not in CACHE_SPLITS:
        raise ValueError(f"split must be one of {list(CACHE_SPLITS)}, got '{split}'")
    cache_dir = Path(cache_dir)
    with np.load(cache_dir / f"{split}.npz") as arrays:
        X, Y, p_last, P_true = (arrays[key] for key in ("X", "Y", "p_last", "P_true"))
    meta = pd.read_parquet(cache_dir / f"meta_{split}.parquet")
    return WindowSet(X=X, Y=Y, p_last=p_last, P_true=P_true, meta=meta)


def load_json(cache_dir: Path, name: str) -> dict[str, Any]:
    """Read one of the JSON files of a cache folder.

    Args:
        cache_dir: Cache folder.
        name: ``scaler``, ``figure_windows`` or ``summary``.

    Returns:
        The parsed content.
    """
    return json.loads((Path(cache_dir) / f"{name}.json").read_text(encoding="utf-8"))

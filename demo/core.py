"""Data access and computations of the demo app (EXECUTION_PLAN Phase 5).

Nothing here imports Streamlit, so every function is testable and shared by ``app.py`` and
``prepare.py``. The demo only **reads** the project's outputs:

- run folders (``runs/<experiment>/<model>/seed_<k>/``): metrics, history, meta, weights;
- the ensembles' saved predictions (``runs/ensembles/<name>/``, step 2.6);
- the generated result tables (``results/*.csv``, steps 3.1 and 3.5), so that the app shows
  exactly the numbers of the report;
- the window cache (``data/cache/<fingerprint>/``) and the scene files (``data/<week>/``).

It never writes into a run folder (TEAM_PLAN: never edit another person's run folder).
Predictions it has to compute itself are stored under ``data/demo/`` (git-ignored, like
the rest of ``data/``), keyed by a stamp so that a retrained model is recomputed.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trajair_forecasting.config import (
    ConfigError,
    DataConfig,
    RunConfig,
    load_data_config,
    load_experiment_config,
)
from trajair_forecasting.data.cache import data_fingerprint, load_json, load_window_set
from trajair_forecasting.data.features import compute_point_features
from trajair_forecasting.data.loader import load_points
from trajair_forecasting.data.windows import WindowSet
from trajair_forecasting.models import build_model
from trajair_forecasting.models.base import Forecaster, ModelContext
from trajair_forecasting.registry.run import list_runs, load_run
from trajair_forecasting.training.figures import RUNWAY_KM
from trajair_forecasting.viz.plots import BEST_ENSEMBLE, select_flights

REPO_ROOT = Path(__file__).resolve().parents[1]
"""Repository root (the demo works from any working directory)."""

DATA_ROOT = REPO_ROOT / "data"
CACHE_ROOT = DATA_ROOT / "cache"
DEMO_ROOT = DATA_ROOT / "demo"
RUNS_ROOT = REPO_ROOT / "runs"
ENSEMBLES_ROOT = RUNS_ROOT / "ensembles"
RESULTS_DIR = REPO_ROOT / "results"
ABLATIONS_FIGURE = REPO_ROOT / "report" / "figures" / "ablations" / "ablations.png"
CONFIG_DIR = REPO_ROOT / "configs"
EDA_FIGURES = REPO_ROOT / "report" / "figures" / "eda"
EXECUTION_PLAN = REPO_ROOT / "docs" / "EXECUTION_PLAN.md"

RUNWAY = np.asarray(RUNWAY_KM, dtype=float)
"""Runway segment ``[[x0, y0], [x1, y1]]`` in km (EDA-2)."""

FIELD_ELEVATION_KM = 0.380
"""KBTP field elevation (1,248 ft), used to draw the runway in 3D (``z`` is barometric)."""

CALM_WIND_MPS = 1.0
"""Below this along-runway wind, the runway in use is not decided by the wind (EDA-6)."""

SceneKey = tuple[str, str, int]
"""``(week, source_split, scene)``: one scene file."""


# --------------------------------------------------------------------------- models


@dataclass(frozen=True)
class ModelInfo:
    """Display information of one model of the ladder.

    Attributes:
        name: Registry name (``configs/models/<name>.yaml``).
        label: Name shown in the app.
        family: ``physics``, ``classical``, ``deep`` or ``ensemble``.
        color: Colour used for this model in every chart.
        symbol: Plotly marker symbol (identity is never carried by colour alone).
        dash: Plotly line dash (the physics baseline is a dotted grey reference).
    """

    name: str
    label: str
    family: str
    color: str
    symbol: str = "circle"
    dash: str = "solid"


MODELS: dict[str, ModelInfo] = {
    info.name: info
    for info in (
        ModelInfo("constant_velocity", "Constant velocity", "physics", "#7f7f7f", "circle", "dot"),
        ModelInfo("ridge", "Ridge", "classical", "#f2a600", "square"),
        ModelInfo("knn", "k-NN", "classical", "#ec4647", "diamond"),
        ModelInfo("lightgbm", "LightGBM", "classical", "#008a17", "triangle-down"),
        ModelInfo("mlp", "MLP", "deep", "#00b894", "square"),
        ModelInfo("gru", "GRU", "deep", "#6a4ce2", "diamond"),
        ModelInfo("transformer", "Transformer", "deep", "#e24d8b", "triangle-down"),
        ModelInfo(BEST_ENSEMBLE, "Ensemble (NN + LightGBM)", "ensemble", "#f47230", "circle"),
    )
}
"""The seven models of the ladder in ladder order (PROJECT_PLAN §3.3), then the best ensemble.

Colours: the true future is blue (``#257de0``), the physics baseline a dotted grey reference,
and the learned models take the hues of a categorical palette checked for colour-vision
deficiency (adjacent pairs in ladder order; the default set below is safe for every pair).
"""

DEFAULT_MODELS: tuple[str, ...] = ("constant_velocity", "mlp", BEST_ENSEMBLE)
"""Models shown when the app opens: physics, the cheapest single model and the best ensemble
(report §9). The others are added from the "Models & Split" menu."""

WEEK_LABELS: dict[str, str] = {
    "7days1": "Week 1 (Sep 2020)",
    "7days2": "Week 2 (Mar 2021)",
    "7days3": "Week 3 (Jan 2021)",
    "7days4": "Week 4 (Apr 2021)",
}
"""Human-readable labels for the four recorded TrajAir weeks."""


def week_label(week: str) -> str:
    """Return a clean display label for a TrajAir week folder name.

    Args:
        week: Folder name such as ``7days1``.

    Returns:
        Human-friendly week name.
    """
    return WEEK_LABELS.get(week, week)


_EXTRA_COLORS = ("#e377c2", "#bcbd22", "#7f7f7f", "#aec7e8", "#ffbb78")


def model_info(name: str) -> ModelInfo:
    """Return the display information of a model, also for models outside the ladder.

    Args:
        name: Model name.

    Returns:
        The ladder entry, or a generic entry with a stable extra colour.
    """
    if name in MODELS:
        return MODELS[name]
    color = _EXTRA_COLORS[sum(map(ord, name)) % len(_EXTRA_COLORS)]
    return ModelInfo(name, name, "other", color)


def model_order(name: str) -> int:
    """Return the position of a model on the ladder (unknown models go last).

    Args:
        name: Model name.

    Returns:
        Sort key.
    """
    names = list(MODELS)
    return names.index(name) if name in names else len(names)


# --------------------------------------------------------------------------- runs


@dataclass(frozen=True)
class RunInfo:
    """One run folder, read-only.

    Attributes:
        experiment: Experiment name.
        model: Model name.
        seed: Seed.
        run_dir: Absolute run folder.
        family: Model family.
        status: ``running``, ``completed`` or ``failed``.
        meta: Content of ``meta.json``.
        config: Resolved run configuration.
    """

    experiment: str
    model: str
    seed: int
    run_dir: Path
    family: str
    status: str
    meta: dict[str, Any] = field(repr=False)
    config: RunConfig = field(repr=False)

    def metrics(self, split: str) -> dict[str, Any] | None:
        """Read ``eval/<split>/metrics.json``.

        Args:
            split: ``val`` or ``test``.

        Returns:
            The metrics, or ``None`` if the run was not evaluated on that split.
        """
        path = self.run_dir / "eval" / split / "metrics.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def history(self) -> pd.DataFrame:
        """Read ``history.csv``.

        Returns:
            One row per epoch (empty if missing).
        """
        path = self.run_dir / "history.csv"
        return pd.read_csv(path) if path.is_file() else pd.DataFrame()


@dataclass(frozen=True)
class EnsembleRun:
    """An ensemble folder seen as a run by :func:`horizon_table` and :func:`grouped_table`.

    Attributes:
        name: Ensemble name (also used as the model name).
        root: Root folder of the ensembles.
    """

    name: str
    root: Path = ENSEMBLES_ROOT

    @property
    def model(self) -> str:
        """The ensemble's name, used as its model name in the tables."""
        return self.name

    @property
    def seed(self) -> int:
        """An ensemble has no seed of its own (0)."""
        return 0

    def metrics(self, split: str) -> dict[str, Any] | None:
        """Read ``eval/<split>/metrics.json`` (``None`` if not evaluated)."""
        path = Path(self.root) / self.name / "eval" / split / "metrics.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def read_run(run_dir: Path) -> RunInfo:
    """Open a run folder without modifying it.

    Args:
        run_dir: Run folder.

    Returns:
        The run.
    """
    record = load_run(Path(run_dir))
    meta = record.meta
    return RunInfo(
        experiment=record.config.experiment.name,
        model=record.config.model.name,
        seed=record.config.seed,
        run_dir=Path(run_dir).resolve(),
        family=record.config.model.family,
        status=meta.get("status") or "unknown",
        meta=meta,
        config=record.config,
    )


def list_experiments(runs_root: Path = RUNS_ROOT) -> list[str]:
    """List the experiments that have at least one run (tuning folders excluded).

    Args:
        runs_root: Root folder of all runs.

    Returns:
        Experiment names, ``main`` first.
    """
    if not Path(runs_root).is_dir():
        return []
    names = [
        path.name
        for path in Path(runs_root).iterdir()
        if path.is_dir()
        and not path.name.startswith(("tune_", "optuna_"))
        and any(path.glob("*/seed_*/meta.json"))
    ]
    return sorted(names, key=lambda name: (name != "main", name))


def discover_runs(
    experiment: str, runs_root: Path = RUNS_ROOT, completed_only: bool = True
) -> list[RunInfo]:
    """Read every run of an experiment.

    Folders that cannot be read (for example a configuration written by a newer version of
    the code) are skipped rather than breaking the app.

    Args:
        experiment: Experiment name.
        runs_root: Root folder of all runs.
        completed_only: Keep only completed runs.

    Returns:
        Runs sorted by ladder order, then seed.
    """
    runs = []
    for path in list_runs(experiment, Path(runs_root)):
        try:
            run = read_run(path)
        except (ConfigError, OSError, ValueError, KeyError):
            continue
        if completed_only and run.status != "completed":
            continue
        runs.append(run)
    return sorted(runs, key=lambda run: (model_order(run.model), run.model, run.seed))


def test_unlocked(experiment: str, config_dir: Path = CONFIG_DIR) -> bool:
    """Tell whether the experiment's test set is unlocked (§4.6, a human decision).

    Args:
        experiment: Experiment name.
        config_dir: Configuration folder.

    Returns:
        ``True`` only if ``test_unlocked: true`` in the experiment file.
    """
    try:
        return bool(load_experiment_config(experiment, Path(config_dir)).test_unlocked)
    except ConfigError:
        return False


# --------------------------------------------------------------------------- metrics tables

METRICS: tuple[str, ...] = ("ade", "fde", "ade_horiz", "err_z")
"""Overall accuracy metrics of ``metrics.json`` (km)."""

COST_COLUMNS: tuple[str, ...] = (
    "n_params",
    "flops_per_sample",
    "train_time_s",
    "checkpoint_bytes",
    "epochs_run",
)
"""Cost columns read from ``meta.json``."""


def _flatten(value: Any, prefix: str) -> dict[str, float]:
    """Flatten the numeric leaves of a nested mapping.

    Args:
        value: Mapping, number or anything else.
        prefix: Dotted prefix of ``value``.

    Returns:
        ``{"prefix.key.subkey": number}`` for every numeric leaf.
    """
    if isinstance(value, dict):
        out: dict[str, float] = {}
        for key, item in value.items():
            out.update(_flatten(item, f"{prefix}.{key}"))
        return out
    if isinstance(value, bool) or not isinstance(value, int | float):
        return {}
    return {prefix: float(value)}


def runs_table(runs: list[RunInfo], split: str) -> pd.DataFrame:
    """Build one row per run evaluated on a split: accuracy and cost.

    Args:
        runs: Runs.
        split: ``val`` or ``test``.

    Returns:
        Columns ``experiment, model, label, family, seed``, the overall metrics, the cost
        columns and every numeric value of the ``profile`` block as ``profile.<path>``.
    """
    rows = []
    for run in runs:
        metrics = run.metrics(split)
        if metrics is None:
            continue
        row: dict[str, Any] = {
            "experiment": run.experiment,
            "model": run.model,
            "label": model_info(run.model).label,
            "family": run.family,
            "seed": run.seed,
            "n_windows": metrics.get("n_windows"),
        }
        row.update({key: metrics.get("overall", {}).get(key) for key in METRICS})
        row.update({key: run.meta.get(key) for key in COST_COLUMNS})
        row.update(_flatten(run.meta.get("profile") or {}, "profile"))
        rows.append(row)
    return pd.DataFrame(rows)


def summary_table(table: pd.DataFrame) -> pd.DataFrame:
    """Average the runs of each model over seeds (mean and standard deviation).

    Args:
        table: Output of :func:`runs_table`.

    Returns:
        One row per model in ladder order: ``model, label, family, n_seeds`` and
        ``<column>_mean`` / ``<column>_std`` for every numeric column.
    """
    if table.empty:
        return pd.DataFrame()
    numeric = [
        column
        for column in table.columns
        if column not in ("seed", "n_windows") and pd.api.types.is_numeric_dtype(table[column])
    ]
    grouped = table.groupby("model", sort=False)
    out = grouped[["label", "family"]].first()
    out["n_seeds"] = grouped.size()
    for column in numeric:
        out[f"{column}_mean"] = grouped[column].mean()
        out[f"{column}_std"] = grouped[column].std(ddof=1).fillna(0.0)
    out = out.reset_index()
    return out.sort_values("model", key=lambda s: s.map(model_order)).reset_index(drop=True)


def horizon_table(
    runs: list[RunInfo | EnsembleRun], split: str, pred_step: int = 10
) -> pd.DataFrame:
    """Error by horizon of every run (the report's central figure).

    Args:
        runs: Runs (and ensembles, as :class:`EnsembleRun`).
        split: ``val`` or ``test``.
        pred_step: Seconds between two predicted points.

    Returns:
        Long table ``model, seed, horizon_s, ade``.
    """
    rows = []
    for run in runs:
        metrics = run.metrics(split)
        if metrics is None:
            continue
        for j, value in enumerate(metrics.get("by_horizon", {}).get("ade", []), start=1):
            rows.append(
                {"model": run.model, "seed": run.seed, "horizon_s": j * pred_step, "ade": value}
            )
    return pd.DataFrame(rows)


def grouped_table(runs: list[RunInfo | EnsembleRun], split: str, key: str) -> pd.DataFrame:
    """Metrics per group (``by_week`` or ``by_traffic``) of every run.

    Args:
        runs: Runs.
        split: ``val`` or ``test``.
        key: ``by_week`` or ``by_traffic``.

    Returns:
        Long table ``model, seed, group, ade, fde, n``.
    """
    rows = []
    for run in runs:
        metrics = run.metrics(split)
        if metrics is None:
            continue
        for group, values in (metrics.get(key) or {}).items():
            rows.append(
                {
                    "model": run.model,
                    "seed": run.seed,
                    "group": group,
                    "ade": values.get("ade"),
                    "fde": values.get("fde"),
                    "n": values.get("n"),
                }
            )
    return pd.DataFrame(rows)


def history_table(runs: list[RunInfo]) -> pd.DataFrame:
    """Training histories of the runs that have more than one epoch (networks).

    Args:
        runs: Runs.

    Returns:
        Long table ``model, seed, epoch`` plus every column of ``history.csv``.
    """
    tables = []
    for run in runs:
        history = run.history()
        if len(history) > 1:
            tables.append(history.assign(model=run.model, seed=run.seed))
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


# --------------------------------------------------------------------------- data


def default_data_config(config_dir: Path = CONFIG_DIR) -> DataConfig:
    """Return the main data protocol (``configs/data.yaml``).

    Args:
        config_dir: Configuration folder.

    Returns:
        The data configuration.
    """
    return load_data_config(Path(config_dir))


def cache_dir_for(
    config: DataConfig, data_root: Path = DATA_ROOT, cache_root: Path = CACHE_ROOT
) -> Path:
    """Return the existing window cache of a data configuration (never builds it).

    Args:
        config: Data configuration.
        data_root: Folder with the week folders.
        cache_root: Root of the caches.

    Returns:
        The cache folder.

    Raises:
        FileNotFoundError: If the data or the cache is missing, with the command to run.
    """
    try:
        fingerprint = data_fingerprint(config, Path(data_root))
    except FileNotFoundError:
        raise FileNotFoundError(
            "TrajAir data not found: run `uv run trajair download-data`"
        ) from None
    path = Path(cache_root) / fingerprint
    if not (path / "summary.json").is_file():
        raise FileNotFoundError(
            f"window cache {fingerprint} not found: run `uv run trajair prepare-data`"
        )
    return path


def load_windows(cache_dir: Path, split: str) -> WindowSet:
    """Load the windows of a split from the cache.

    Args:
        cache_dir: Cache folder.
        split: ``train``, ``val`` or ``test``.

    Returns:
        The window set.
    """
    return load_window_set(Path(cache_dir), split)


def cache_summary(cache_dir: Path) -> dict[str, Any]:
    """Read the cache's ``summary.json``.

    Args:
        cache_dir: Cache folder.

    Returns:
        Counts, validation draw and configuration.
    """
    return load_json(Path(cache_dir), "summary")


def figure_windows(cache_dir: Path) -> dict[str, str]:
    """Read the four fixed validation windows (straight, turning, climbing, descending).

    Args:
        cache_dir: Cache folder.

    Returns:
        ``{kind: window_id}``.
    """
    return load_json(Path(cache_dir), "figure_windows")


def load_all_points(data_root: Path = DATA_ROOT, weeks: list[str] | None = None) -> pd.DataFrame:
    """Load every point of the project weeks (train and test folders).

    Args:
        data_root: Folder with the week folders.
        weeks: Weeks to load (default: the data protocol's weeks).

    Returns:
        The points table of :func:`trajair_forecasting.data.loader.load_points`.
    """
    weeks = weeks or default_data_config().weeks
    return load_points(Path(data_root), weeks=weeks)


def feature_columns(feature_names: list[str], names: list[str]) -> list[int]:
    """Return the positions of some input features.

    Args:
        feature_names: All input features, in order.
        names: Wanted features.

    Returns:
        Their indices.

    Raises:
        ValueError: If a feature is missing.
    """
    missing = [name for name in names if name not in feature_names]
    if missing:
        raise ValueError(f"features {missing} are not inputs: {feature_names}")
    return [feature_names.index(name) for name in names]


# --------------------------------------------------------------------------- scenes


def scene_key_of(window_id: str) -> tuple[SceneKey, int, int]:
    """Split a window id into its scene, aircraft and time.

    Args:
        window_id: ``"{week}/{source_split}/{scene}/{aircraft_id}/{t}"``.

    Returns:
        ``((week, source_split, scene), aircraft_id, t)``.
    """
    week, source, scene, aircraft, t = window_id.split("/")
    return (week, source, int(scene)), int(aircraft), int(t)


def scene_catalog(meta: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """Describe every scene that has windows in a split.

    Args:
        meta: Window metadata of the split.
        points: All points.

    Returns:
        One row per scene: ``week, source_split, scene, n_windows, n_predicted`` (aircraft
        with at least one window), ``n_aircraft``, ``max_simultaneous``, ``t0``, ``t1``,
        ``duration_s`` and ``traffic_share`` (share of windows with traffic within 2 km),
        sorted by week and scene.
    """
    keys = ["week", "source_split", "scene"]
    windows = meta.assign(week=meta["week"].astype(str)).groupby(keys, sort=True)
    catalog = windows.agg(
        n_windows=("window_id", "size"),
        n_predicted=("aircraft_id", "nunique"),
        traffic_share=("with_traffic", lambda s: float(pd.Series(s, dtype=float).mean())),
    )
    pts = points[["week", "split", "scene", "aircraft_id", "frame"]].copy()
    pts["week"] = pts["week"].astype(str)
    pts["source_split"] = pts["split"].astype(str)
    wanted = pd.MultiIndex.from_frame(catalog.index.to_frame(index=False))
    pts = pts[pd.MultiIndex.from_frame(pts[keys]).isin(wanted)]
    grouped = pts.groupby(keys)
    scenes = grouped.agg(
        n_aircraft=("aircraft_id", "nunique"), t0=("frame", "min"), t1=("frame", "max")
    )
    scenes["max_simultaneous"] = pts.groupby([*keys, "frame"]).size().groupby(level=keys).max()
    out = catalog.join(scenes, how="left").reset_index()
    out["duration_s"] = out["t1"] - out["t0"] + 1
    return out


@dataclass
class Track:
    """The points of one aircraft in one scene, as arrays sorted by frame.

    Attributes:
        aircraft_id: Aircraft id (ICAO address in decimal).
        frames: Frames ``(n,)``.
        xyz: Positions ``(n, 3)`` in km.
        wind: Wind ``(n, 2)`` in m/s.
    """

    aircraft_id: int
    frames: np.ndarray
    xyz: np.ndarray
    wind: np.ndarray

    def at(self, t: int) -> int | None:
        """Return the index of frame ``t``, if the aircraft is present then.

        Args:
            t: Frame.

        Returns:
            Index into the arrays, or ``None``.
        """
        i = int(np.searchsorted(self.frames, t))
        return i if i < len(self.frames) and self.frames[i] == t else None

    def between(self, start: int, end: int) -> np.ndarray:
        """Return the positions with ``start <= frame <= end``.

        Args:
            start: First frame.
            end: Last frame.

        Returns:
            Positions ``(k, 3)``.
        """
        i, j = np.searchsorted(self.frames, [start, end + 1])
        return self.xyz[i:j]


@dataclass
class SceneData:
    """Everything the replay needs about one scene.

    Attributes:
        key: The scene.
        tracks: ``{aircraft_id: Track}``.
        lookup: ``{(aircraft_id, t): row}`` for the scene's windows (rows of the split
            arrays).
        t0: First frame of the scene.
        t1: Last frame of the scene.
    """

    key: SceneKey
    tracks: dict[int, Track]
    lookup: dict[tuple[int, int], int]
    t0: int
    t1: int

    def window_times(self, aircraft_id: int) -> np.ndarray:
        """Return the sorted frames at which an aircraft has a window (a prediction).

        Args:
            aircraft_id: Aircraft.

        Returns:
            Frames ``(k,)``.
        """
        return np.asarray(sorted(t for (a, t) in self.lookup if a == aircraft_id), dtype=np.int64)

    def present_at(self, t: int) -> list[int]:
        """Return the aircraft present at frame ``t``.

        Args:
            t: Frame.

        Returns:
            Aircraft ids.
        """
        return [a for a, track in self.tracks.items() if track.at(t) is not None]


def scene_data(windows: WindowSet, points: pd.DataFrame, key: SceneKey) -> SceneData:
    """Gather the tracks and windows of one scene.

    Args:
        windows: Windows of the split.
        points: All points.
        key: The scene.

    Returns:
        The scene's data.
    """
    week, source, scene = key
    mask = (points["week"] == week) & (points["split"] == source) & (points["scene"] == scene)
    pts = points.loc[mask].sort_values(["aircraft_id", "frame"])
    tracks = {
        int(aircraft): Track(
            aircraft_id=int(aircraft),
            frames=group["frame"].to_numpy(np.int64),
            xyz=group[["x", "y", "z"]].to_numpy(np.float64),
            wind=group[["wind_x", "wind_y"]].to_numpy(np.float64),
        )
        for aircraft, group in pts.groupby("aircraft_id", sort=True)
    }
    meta = windows.meta
    in_scene = (
        (meta["week"].astype(str) == week)
        & (meta["source_split"].astype(str) == source)
        & (meta["scene"] == scene)
    ).to_numpy()
    rows = np.flatnonzero(in_scene)
    lookup = {
        (int(a), int(t)): int(r)
        for a, t, r in zip(
            meta["aircraft_id"].to_numpy()[rows], meta["t"].to_numpy()[rows], rows, strict=True
        )
    }
    return SceneData(
        key=key,
        tracks=tracks,
        lookup=lookup,
        t0=int(pts["frame"].min()),
        t1=int(pts["frame"].max()),
    )


def icao(aircraft_id: int) -> str:
    """Write an aircraft id as its 24-bit ICAO address in hexadecimal.

    Args:
        aircraft_id: Decimal id of the dataset.

    Returns:
        For example ``"A20F02"`` for 10620674.
    """
    return f"{int(aircraft_id):06X}"


# --------------------------------------------------------------------------- predictions


def window_errors(predicted: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Distance between predicted and true positions at every horizon.

    Args:
        predicted: Positions ``(N, T, 3)`` or ``(T, 3)`` in km.
        truth: Same shape.

    Returns:
        Distances ``(N, T)`` or ``(T,)`` in km (3D), float64.
    """
    return np.linalg.norm(np.asarray(predicted, np.float64) - truth, axis=-1)


def _weights_signature(run_dir: Path) -> list[list[Any]]:
    """Describe the fitted-state files of a run (to detect a retrained model).

    Args:
        run_dir: Run folder.

    Returns:
        ``[name, size, mtime_ns]`` for each state file that exists.
    """
    names = ["checkpoints/best.pt", "model.json", "model.joblib"]
    out = []
    for name in names:
        path = Path(run_dir) / name
        if path.is_file():
            stat = path.stat()
            out.append([name, stat.st_size, stat.st_mtime_ns])
    return out


def prediction_stamp(run: RunInfo, cache_dir: Path) -> dict[str, Any]:
    """Identify the state a set of demo predictions was computed from.

    Args:
        run: The run.
        cache_dir: Cache folder of the windows.

    Returns:
        Config hash, finish time, data fingerprint and weight files.
    """
    return {
        "config_hash": run.meta.get("config_hash"),
        "finished_at": run.meta.get("finished_at"),
        "data_fingerprint": Path(cache_dir).name,
        "weights": _weights_signature(run.run_dir),
    }


def demo_prediction_path(run: RunInfo, split: str, demo_root: Path = DEMO_ROOT) -> Path:
    """Return where the demo stores the predictions it computed for a run.

    Args:
        run: The run.
        split: ``val`` or ``test``.
        demo_root: Demo folder under ``data/``.

    Returns:
        ``<demo_root>/predictions/<experiment>/<model>/seed_<k>/<split>.npz``.
    """
    return (
        Path(demo_root)
        / "predictions"
        / run.experiment
        / run.model
        / f"seed_{run.seed}"
        / f"{split}.npz"
    )


def load_model(run: RunInfo, cache_dir: Path, device: str = "cpu") -> Forecaster:
    """Rebuild a fitted model from its run folder (as ``evaluate_run`` does).

    Classical models whose git-ignored ``model.joblib`` stays on another machine are refitted
    in memory from the cache's training/validation windows without modifying ``run.run_dir``.

    Args:
        run: The run.
        cache_dir: Cache folder of the run's data (holds ``scaler.json``).
        device: Device of networks (the demo runs on CPU).

    Returns:
        The fitted model.

    Raises:
        KeyError: If the model is not implemented on this branch.
        FileNotFoundError: If a non-classical model's fitted state is missing.
    """
    cache_path = Path(cache_dir)
    model = build_model(
        run.model,
        run.config.model.params,
        ModelContext.from_cache(cache_path, run.config.data),
    )
    if hasattr(model, "device"):
        import torch

        model.device = torch.device(device)
    try:
        model.load(run.run_dir)
    except FileNotFoundError:
        if run.family != "classical":
            raise
        train = load_windows(cache_path, "train")
        val = load_windows(cache_path, "val")
        model.fit(train, val, None)
    return model


def _align(ids: np.ndarray, table: pd.DataFrame, n_points: int) -> np.ndarray | None:
    """Align a predictions table to window ids.

    Args:
        ids: Wanted window ids ``(N,)``.
        table: ``window_id, x01, y01, z01, …``.
        n_points: Number of predicted points.

    Returns:
        Positions ``(N, T, 3)``, or ``None`` if a window is missing.
    """
    index = pd.Index(table["window_id"]).get_indexer(ids)
    if (index < 0).any():
        return None
    values = table.drop(columns="window_id").to_numpy(np.float32)
    return values[index].reshape(len(ids), n_points, 3)


def load_predictions(
    run: RunInfo,
    split: str,
    windows: WindowSet,
    cache_dir: Path,
    demo_root: Path = DEMO_ROOT,
    compute: bool = True,
    progress: Callable[[float], None] | None = None,
    chunk: int = 16384,
) -> tuple[np.ndarray | None, str]:
    """Return a run's predicted positions for every window of a split.

    Sources, in order: the run's own ``predictions/<split>.parquet`` (written by
    ``trajair evaluate``), the demo's stored predictions if their stamp still matches, or
    a fresh prediction with the run's fitted model (then stored under ``data/demo``).

    Args:
        run: The run.
        split: ``val`` or ``test``.
        windows: Windows of the split (from the run's cache).
        cache_dir: Cache folder of the windows.
        demo_root: Demo folder.
        compute: Allow running the model when nothing is stored.
        progress: Called with the done fraction while computing.
        chunk: Windows per prediction batch.

    Returns:
        ``(positions (N, T, 3) float32, source)`` with source ``run``, ``demo`` or
        ``computed``; ``(None, reason)`` if the predictions are not available.
    """
    ids = windows.meta["window_id"].to_numpy()
    n_points = windows.P_true.shape[1]
    own = run.run_dir / "predictions" / f"{split}.parquet"
    if own.is_file():
        aligned = _align(ids, pd.read_parquet(own), n_points)
        if aligned is not None:
            return aligned, "run"

    stamp = prediction_stamp(run, cache_dir)
    stored = demo_prediction_path(run, split, demo_root)
    stamp_path = stored.with_suffix(".json")
    if stored.is_file() and stamp_path.is_file():
        if json.loads(stamp_path.read_text(encoding="utf-8")) == stamp:
            with np.load(stored) as arrays:
                positions = arrays["positions"]
            if positions.shape == windows.P_true.shape:
                return positions, "demo"
    if not compute:
        return None, "not computed"

    try:
        model = load_model(run, cache_dir)
    except Exception as error:  # a missing model must never break the app
        return None, f"{type(error).__name__}: {error}"
    parts = []
    n = len(windows)
    for start in range(0, n, chunk):
        parts.append(model.predict(windows.X[start : start + chunk]))
        if progress is not None:
            progress(min(1.0, (start + chunk) / n))
    offsets = np.concatenate(parts) if parts else np.zeros_like(windows.Y)
    positions = (windows.p_last[:, None, :].astype(np.float64) + offsets).astype(np.float32)
    stored.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(stored, positions=positions)
    stamp_path.write_text(json.dumps(stamp, indent=2), encoding="utf-8")
    return positions, "computed"


def compatible_runs(runs: list[RunInfo], cache_dir: Path) -> tuple[list[RunInfo], list[RunInfo]]:
    """Split runs into those trained on a cache's windows and the others.

    The replay can only show models that predict the same windows (an ablation with a
    60 s history has other windows).

    Args:
        runs: Runs.
        cache_dir: Cache folder used by the replay.

    Returns:
        ``(compatible, incompatible)``.
    """
    fingerprint = Path(cache_dir).name
    ok = [run for run in runs if run.meta.get("data_fingerprint") in (fingerprint, None)]
    return ok, [run for run in runs if run not in ok]


def one_run_per_model(runs: list[RunInfo], seed: int | None = None) -> dict[str, RunInfo]:
    """Pick one run per model: the requested seed, else the smallest seed.

    Args:
        runs: Runs.
        seed: Preferred seed.

    Returns:
        ``{model: run}`` in ladder order.
    """
    chosen: dict[str, RunInfo] = {}
    for run in sorted(runs, key=lambda r: (model_order(r.model), r.model, r.seed)):
        current = chosen.get(run.model)
        if current is None or (run.seed == seed and current.seed != seed):
            chosen[run.model] = run
    return chosen


# --------------------------------------------------------------------------- ensembles


def ensemble_available(name: str, experiment: str, split: str, root: Path = ENSEMBLES_ROOT) -> bool:
    """Tell whether an ensemble of an experiment's runs has saved predictions for a split.

    Args:
        name: Ensemble name (``configs/ensembles.yaml``).
        experiment: Experiment shown by the app.
        split: ``val`` or ``test``.
        root: Root folder of the ensembles.

    Returns:
        ``True`` if ``<root>/<name>/predictions/<split>.parquet`` exists and the ensemble's
        members belong to ``experiment``.
    """
    folder = Path(root) / name
    meta_path = folder / "meta.json"
    if not meta_path.is_file() or not (folder / "predictions" / f"{split}.parquet").is_file():
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return meta.get("experiment") == experiment


def load_ensemble_predictions(
    name: str, split: str, windows: WindowSet, root: Path = ENSEMBLES_ROOT
) -> tuple[np.ndarray | None, str]:
    """Read an ensemble's saved predictions (written by ``trajair ensemble``).

    An ensemble is never recomputed by the demo: it only averages saved predictions.

    Args:
        name: Ensemble name.
        split: ``val`` or ``test``.
        windows: Windows of the split.
        root: Root folder of the ensembles.

    Returns:
        ``(positions (N, T, 3) float32, "ensemble")``, or ``(None, reason)``.
    """
    path = Path(root) / name / "predictions" / f"{split}.parquet"
    if not path.is_file():
        return None, "no saved predictions (run `trajair ensemble`)"
    aligned = _align(
        windows.meta["window_id"].to_numpy(), pd.read_parquet(path), windows.P_true.shape[1]
    )
    if aligned is None:
        return None, "saved predictions do not cover these windows"
    return aligned, "ensemble"


# --------------------------------------------------------------------------- highlights

HIGHLIGHT_KINDS: tuple[str, ...] = (
    "turning",
    "straight",
    "climbing",
    "descending",
    "circuits",
    "learning_wins",
    "physics_wins",
    "disagree",
    "all_fail",
    "all_good",
    "physics_fails",
)
"""Kinds of remarkable moments, in display order."""


def rule_windows(windows: WindowSet, ensemble_positions: np.ndarray | None) -> dict[str, str]:
    """Pick the test flights of the report's qualitative figure, with the report's rule.

    A straight, a turning, a climbing and a descending window (the rule of the per-epoch
    figures), plus ``all_fail``: the window at the 99th percentile of the best ensemble's
    error (the report's failure case). Same rule, same windows as
    ``report/figures/qualitative/flights.png``.

    Args:
        windows: Test windows.
        ensemble_positions: Best ensemble's predictions ``(N, T, 3)``; without them the
            failure case is left out.

    Returns:
        ``{kind: window_id}``; empty if the rule cannot be applied.
    """
    if ensemble_positions is None:
        ade = np.zeros(len(windows))
    else:
        ade = window_errors(ensemble_positions, windows.P_true).mean(axis=1)
    try:
        flights = select_flights(windows, ade)
    except ValueError:
        return {}
    ids = windows.meta["window_id"].to_numpy()
    out = {kind: str(ids[i]) for kind, i in flights.items() if kind != "failure"}
    if ensemble_positions is not None:
        out["all_fail"] = str(ids[flights["failure"]])
    return out


RUNWAY_BOX_KM: tuple[float, float, float] = (-0.2, 1.7, 0.1)
"""``(x_min, x_max, |y| max)`` of the box around runway 08/26 used to count runway passes."""


def runway_passes(xyz: np.ndarray) -> int:
    """Count how many times a track enters the box around the runway.

    An aircraft flying training circuits (take-off, traffic pattern, touch-and-go) passes
    over the runway once per lap.

    Args:
        xyz: Positions ``(n, 3)`` in time order (km).

    Returns:
        Number of entries into :data:`RUNWAY_BOX_KM` (a track that starts inside counts 1).
    """
    x_min, x_max, y_max = RUNWAY_BOX_KM
    inside = (xyz[:, 0] > x_min) & (xyz[:, 0] < x_max) & (np.abs(xyz[:, 1]) < y_max)
    if not len(inside):
        return 0
    return int(inside[0]) + int(np.sum(inside[1:] & ~inside[:-1]))


def circuit_window(
    windows: WindowSet,
    points: pd.DataFrame,
    physics: np.ndarray,
    learned: np.ndarray,
) -> str | None:
    """Pick a window of the aircraft that flies the most training circuits.

    The aircraft is the track of the split with the most runway passes (ties: more
    windows); its window is the one where the learned model beats physics by the most, the
    moment the learned pattern is most visible.

    Args:
        windows: Windows of the split.
        points: Scene points (all weeks and folders).
        physics: Constant-velocity predictions ``(N, T, 3)``.
        learned: Predictions of the learned model shown (the best ensemble) ``(N, T, 3)``.

    Returns:
        A window id, or ``None`` if no track passes the runway twice.
    """
    meta = windows.meta
    keys = meta[["week", "source_split", "scene", "aircraft_id"]].drop_duplicates()
    best: tuple[int, int, tuple] | None = None
    counts = meta.groupby(["week", "source_split", "scene", "aircraft_id"]).size()
    merged = points.merge(
        keys.rename(columns={"source_split": "split"}),
        on=["week", "split", "scene", "aircraft_id"],
    )
    for key, track in merged.sort_values("frame").groupby(
        ["week", "split", "scene", "aircraft_id"], observed=True
    ):
        passes = runway_passes(track[["x", "y", "z"]].to_numpy(np.float64))
        score = (passes, int(counts.get(key, 0)), key)
        if passes >= 2 and (best is None or score[:2] > best[:2]):
            best = score
    if best is None:
        return None
    week, split, scene, aircraft = best[2]
    rows = np.flatnonzero(
        (meta["week"] == week).to_numpy()
        & (meta["source_split"] == split).to_numpy()
        & (meta["scene"] == scene).to_numpy()
        & (meta["aircraft_id"] == aircraft).to_numpy()
        & ~meta["ground_at_t"].to_numpy(bool)
    )
    if not len(rows):
        return None
    gain = window_errors(physics[rows], windows.P_true[rows]).mean(axis=1) - window_errors(
        learned[rows], windows.P_true[rows]
    ).mean(axis=1)
    return str(meta["window_id"].iloc[rows[int(np.argmax(gain))]])


@dataclass(frozen=True)
class TourStep:
    """One step of the guided tour (a 5-minute presentation of the test flights).

    Attributes:
        kind: Key moment it opens (:data:`HIGHLIGHT_KINDS`).
        title: Short title, shown in the step list.
        text: What to look at, shown above the map while the step's flight is open.
    """

    kind: str
    title: str
    text: str


TOUR: tuple[TourStep, ...] = (
    TourStep(
        "turning",
        "1 · A turn: physics vs learning",
        "The aircraft is about to turn back (180°). Physics (grey dots) can only continue "
        "straight; the learned models have seen thousands of turns at this airport and bend "
        "with it. Press Play to watch the turn happen.",
    ),
    TourStep(
        "climbing",
        "2 · Take-off and climb",
        "The aircraft is taking off again after a lap of the pattern. In the next two minutes "
        "it climbs about 450 m and turns left onto the next leg. Physics keeps the heading "
        "and misses the turn; the learned models predict both the turn and the climb "
        "(altitude profile, right).",
    ),
    TourStep(
        "circuits",
        "3 · Training circuits",
        "This aircraft flies lap after lap of the traffic pattern: take off, fly the "
        "rectangle around the runway, touch down, take off again (touch-and-go, typical of "
        "flight training). The models learned this pattern from the data alone, with no map "
        "of the airport. Press Play to follow the laps.",
    ),
    TourStep(
        "straight",
        "4 · When physics wins",
        "This aircraft crosses over the airport and keeps flying straight. Physics is right; "
        "the learned models predict a turn, as most aircraft make one here. A single "
        "prediction is a bet on the most common future.",
    ),
    TourStep(
        "all_fail",
        "5 · A hard case",
        "One of the largest errors of the best ensemble. A slow aircraft climbs out past the "
        "runway end: the models predict the usual turn back towards the airport, but it "
        "heads away north. The last 11 s cannot tell which, so any single prediction can "
        "miss; predicting several possible futures is the next step.",
    ),
)
"""The guided tour, in presentation order (about one minute per step)."""


def highlights(
    meta: pd.DataFrame,
    ade: dict[str, np.ndarray],
    fixed: dict[str, str] | None = None,
) -> dict[str, str]:
    """Find remarkable windows to jump to (the report's qualitative examples).

    Only airborne windows (not on the ground at ``t``) are candidates.

    Args:
        meta: Window metadata of the split.
        ade: ``{model: per-window ADE (N,)}`` for the models shown.
        fixed: Windows chosen by rule (``straight``, ``turning``, ...): the four fixed
            validation windows, or the report's test flights (:func:`rule_windows`).

    Returns:
        ``{kind: window_id}`` for the kinds that can be computed.
    """
    out: dict[str, str] = {}
    ids = meta["window_id"].to_numpy()
    for kind, window_id in (fixed or {}).items():
        if window_id in set(ids):
            out[kind] = window_id
    if not ade:
        return out
    airborne = ~meta["ground_at_t"].to_numpy(bool)
    if not airborne.any():
        return out

    def best(score: np.ndarray) -> str:
        """Return the id of the airborne window with the highest score."""
        masked = np.where(airborne, score, -np.inf)
        return str(ids[int(np.argmax(masked))])

    models = list(ade)
    stack = np.stack([ade[m] for m in models])
    physics = ade.get("constant_velocity")
    learned = [m for m in models if m != "constant_velocity"]
    if physics is not None:
        out["physics_fails"] = best(physics)
    if physics is not None and learned:
        best_learned = np.min(np.stack([ade[m] for m in learned]), axis=0)
        out["learning_wins"] = best(physics - best_learned)
        out["physics_wins"] = best(best_learned - physics)
    if len(models) >= 2:
        out["disagree"] = best(stack.max(axis=0) - stack.min(axis=0))
        out.setdefault("all_fail", best(stack.min(axis=0)))
        out["all_good"] = best(-stack.max(axis=0))
    return {kind: out[kind] for kind in HIGHLIGHT_KINDS if kind in out}


# --------------------------------------------------------------------------- wind


def with_wind(X: np.ndarray, feature_names: list[str], wind_x: float, wind_y: float) -> np.ndarray:
    """Replace the wind of input windows (every observed step).

    Args:
        X: Raw inputs ``(N, obs_len, F)`` or ``(obs_len, F)``.
        feature_names: Input feature names.
        wind_x: Wind along the runway (m/s, positive towards +x).
        wind_y: Wind across the runway (m/s, positive towards +y).

    Returns:
        A modified copy.

    Raises:
        ValueError: If the wind is not an input feature.
    """
    columns = feature_columns(feature_names, ["wind_x", "wind_y"])
    out = np.array(X, dtype=np.float32, copy=True)
    out[..., columns[0]] = wind_x
    out[..., columns[1]] = wind_y
    return out


def model_uses_wind(run: RunInfo) -> bool:
    """Tell whether a model can react to the wind.

    Args:
        run: The run.

    Returns:
        ``False`` for physics models and for runs trained without the wind features.
    """
    return run.family != "physics" and "wind" in run.config.data.features


def wind_summary(wind_x: float, wind_y: float) -> dict[str, Any]:
    """Describe a wind in pilot terms (EDA-2 and EDA-6).

    ``wind_x`` is the wind's motion along ``x``: aircraft take off and land against it, so
    with ``wind_x > 0`` they land towards ``-x`` and fly the left-hand pattern on the
    ``y < 0`` side (95 % of downwind points, EDA-2), and the reverse with ``wind_x < 0``.

    Args:
        wind_x: Wind along the runway (m/s).
        wind_y: Wind across the runway (m/s).

    Returns:
        ``speed_mps``, ``speed_kt``, ``landing`` (``"-x"``, ``"+x"`` or ``None`` when
        calm along the runway), ``pattern_side`` (``"y<0"``, ``"y>0"`` or ``None``) and
        ``crosswind_mps``.
    """
    speed = float(np.hypot(wind_x, wind_y))
    if abs(wind_x) < CALM_WIND_MPS:
        landing, side = None, None
    elif wind_x > 0:
        landing, side = "-x", "y<0"
    else:
        landing, side = "+x", "y>0"
    return {
        "speed_mps": speed,
        "speed_kt": speed * 1.943844,
        "landing": landing,
        "pattern_side": side,
        "crosswind_mps": abs(float(wind_y)),
    }


# --------------------------------------------------------------------------- EDA


def airborne_points(points: pd.DataFrame, max_points: int = 400_000, seed: int = 0) -> pd.DataFrame:
    """Return training-folder points with their ground speed, for the density map.

    Only the official ``train`` folders are used (the test set stays untouched).

    Args:
        points: All points.
        max_points: Random subsample size (keeps the map fast).
        seed: Seed of the subsample.

    Returns:
        Columns ``x, y, z, wind_x, wind_y, speed_mps``.
    """
    train = points[points["split"] == "train"].reset_index(drop=True)
    speed = compute_point_features(train).speed_mps
    table = train[["x", "y", "z", "wind_x", "wind_y"]].assign(speed_mps=speed)
    if len(table) > max_points:
        table = table.sample(max_points, random_state=seed)
    return table.reset_index(drop=True)


# --------------------------------------------------------------------------- project progress

_PHASE = re.compile(r"^## Phase (\d+): (.+?)(?: \((.+)\))?\s*$")
_STEP = re.compile(r"^### \[( |x|~)\] (\d+\.\d+) (.+?)\s*$")
_STATUS = {"x": "done", "~": "in_progress", " ": "todo"}


def plan_progress(path: Path = EXECUTION_PLAN) -> pd.DataFrame:
    """Read the step check boxes of ``docs/EXECUTION_PLAN.md``.

    Args:
        path: The execution plan.

    Returns:
        One row per step: ``phase, phase_title, dates, step, title, status`` (``done``,
        ``in_progress`` or ``todo``); empty if the file is missing.
    """
    if not Path(path).is_file():
        return pd.DataFrame(columns=["phase", "phase_title", "dates", "step", "title", "status"])
    rows, phase = [], None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if match := _PHASE.match(line):
            phase = (int(match.group(1)), match.group(2), match.group(3) or "")
        elif (match := _STEP.match(line)) and phase is not None:
            title = match.group(3).replace("`", "")
            rows.append(
                {
                    "phase": phase[0],
                    "phase_title": phase[1],
                    "dates": phase[2],
                    "step": match.group(2),
                    "title": title,
                    "status": _STATUS[match.group(1)],
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- generated results


def _read_results(name: str, results_dir: Path) -> pd.DataFrame:
    """Read ``results/<name>.csv`` (empty if missing)."""
    path = Path(results_dir) / f"{name}.csv"
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def results_leaderboard(
    split: str, experiment: str = "main", results_dir: Path = RESULTS_DIR
) -> pd.DataFrame:
    """Accuracy and cost of every model and ensemble, from the report's generated tables.

    Args:
        split: ``val`` or ``test``.
        experiment: Experiment of the tables (``main``).
        results_dir: Folder of ``trajair aggregate`` / ``trajair intervals`` outputs.

    Returns:
        One row per model or ensemble, in the order of ``<experiment>_summary.csv``:
        ``model, label, kind, n_runs, ade, ade_std, ade_low, ade_high, fde, fde_std,
        ade_horiz, err_z, ade_alone, ade_with_traffic, n_params, cpu_ms`` (km and ms);
        empty if the split was not evaluated.
    """
    summary = _read_results(f"{experiment}_summary", results_dir)
    column = f"{split}_ade_mean"
    if summary.empty or column not in summary or summary[column].isna().all():
        return pd.DataFrame()
    table = pd.DataFrame(
        {
            "model": summary["model"],
            "label": summary["label"],
            "kind": summary["kind"],
            "n_runs": summary["n_runs"],
            "ade": summary[f"{split}_ade_mean"],
            "ade_std": summary[f"{split}_ade_std"],
            "fde": summary[f"{split}_fde_mean"],
            "fde_std": summary[f"{split}_fde_std"],
            "ade_horiz": summary[f"{split}_ade_horiz_mean"],
            "err_z": summary[f"{split}_err_z_mean"],
            "ade_alone": summary[f"{split}_ade_alone_mean"],
            "ade_with_traffic": summary[f"{split}_ade_with_traffic_mean"],
            "n_params": summary["n_params"],
            "cpu_ms": summary["cpu_batch_1_ms"],
        }
    )
    intervals = _read_results(f"{experiment}_intervals", results_dir)
    if not intervals.empty:
        ci = intervals[intervals["split"] == split].set_index("name")
        table["ade_low"] = table["model"].map(ci["ade_low"])
        table["ade_high"] = table["model"].map(ci["ade_high"])
    return table.dropna(subset=["ade"]).reset_index(drop=True)


def results_comparisons(
    split: str, experiment: str = "main", results_dir: Path = RESULTS_DIR
) -> pd.DataFrame:
    """Paired differences with their 95% intervals (report §7.3), for one split.

    Args:
        split: ``val`` or ``test``.
        experiment: Experiment of the tables.
        results_dir: Folder of the generated tables.

    Returns:
        ``comparison, question, delta_ade, delta_low, delta_high, significant,
        share_scenes_a_better``; empty if missing.
    """
    table = _read_results(f"{experiment}_comparisons", results_dir)
    if table.empty:
        return table
    return table[table["split"] == split].drop(columns=["split"]).reset_index(drop=True)


def ablation_gains(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Validation gain of every ablation over its reference, on the common windows (§7.7).

    Args:
        results_dir: Folder of the generated tables.

    Returns:
        ``results/ablations.csv`` with a readable ``variant`` column; positive gains mean
        a lower error than the reference. Empty if missing.
    """
    table = _read_results("ablations", results_dir)
    if table.empty:
        return table
    from trajair_forecasting.viz.plots import ablation_label

    table = table.assign(variant=table["experiment"].map(ablation_label))
    table["model"] = table["model"].map(lambda m: model_info(m).label)
    return table


# --------------------------------------------------------------------------- literature

LITERATURE_BENCHMARKS: tuple[dict[str, Any], ...] = (
    {
        "model": "ASCENT (ICRA 2026)",
        "approach": "Transformer with 5 learned mode queries (best of 5)",
        "ade_km": 0.35,
        "fde_km": 0.58,
        "protocol": "minADE5",
    },
    {
        "model": "TrajAirNet (ICRA 2022)",
        "approach": "TCN + context CNN + graph attention + CVAE (best of 5)",
        "ade_km": 0.78,
        "fde_km": 1.55,
        "protocol": "minADE5",
    },
    {
        "model": "STG-CNN",
        "approach": "Spatio-temporal graph CNN (best of 5)",
        "ade_km": 1.26,
        "fde_km": 2.50,
        "protocol": "minADE5",
    },
    {
        "model": "Transformer-TF",
        "approach": "Original pedestrian Transformer applied to trajectories (best of 5)",
        "ade_km": 1.76,
        "fde_km": 4.13,
        "protocol": "minADE5",
    },
    {
        "model": "Constant velocity (published)",
        "approach": "Physics k=1 baseline (deterministic, K=1 == K=5)",
        "ade_km": 1.86,
        "fde_km": 4.21,
        "protocol": "K=1",
    },
)
"""Published TrajAir results (best of 5, test, mean of the four weeks), as in report Table 5."""


def aircraft_telemetry(
    scene: SceneData,
    windows: WindowSet,
    aircraft_id: int,
    t: int,
) -> dict[str, Any]:
    """Extract instantaneous flight telemetry for one aircraft at frame ``t``.

    Args:
        scene: Scene tracks and window lookup.
        windows: Split windows (metadata for ``n_other``, ``nearest_km``, ``with_traffic``).
        aircraft_id: Focused aircraft.
        t: Current frame (seconds).

    Returns:
        Position ``x, y, z_km, z_ft``, instantaneous ground speed (``speed_mps``,
        ``speed_kt``), climb rate (``climb_mps``, ``climb_fpm``), wind (``wind_x``,
        ``wind_y``), ``window_row``, ``n_other``, ``nearest_km`` and ``with_traffic``.
    """
    track = scene.tracks[aircraft_id]
    idx = track.at(t)
    if idx is None:
        return {"present": False}

    pos = track.xyz[idx]
    wind = track.wind[idx]
    prev = track.at(t - 1)
    if prev is not None:
        dpos = pos - track.xyz[prev]
        speed_mps = float(np.hypot(dpos[0], dpos[1]) * 1000.0)
        climb_mps = float(dpos[2] * 1000.0)
    else:
        nxt = track.at(t + 1)
        if nxt is not None:
            dpos = track.xyz[nxt] - pos
            speed_mps = float(np.hypot(dpos[0], dpos[1]) * 1000.0)
            climb_mps = float(dpos[2] * 1000.0)
        else:
            speed_mps = 0.0
            climb_mps = 0.0

    row = scene.lookup.get((aircraft_id, t))
    meta_row = windows.meta.iloc[row] if row is not None else None
    return {
        "present": True,
        "x": float(pos[0]),
        "y": float(pos[1]),
        "z_km": float(pos[2]),
        "z_ft": float(pos[2] * 3280.8399),
        "speed_mps": speed_mps,
        "speed_kt": speed_mps * 1.943844,
        "climb_mps": climb_mps,
        "climb_fpm": climb_mps * 196.8504,
        "wind_x": float(wind[0]),
        "wind_y": float(wind[1]),
        "window_row": row,
        "n_other": (
            int(meta_row["n_other"]) if meta_row is not None else len(scene.present_at(t)) - 1
        ),
        "nearest_km": (
            float(meta_row["nearest_km"])
            if meta_row is not None and pd.notna(meta_row["nearest_km"])
            else None
        ),
        "with_traffic": (
            bool(meta_row["with_traffic"])
            if meta_row is not None and pd.notna(meta_row["with_traffic"])
            else None
        ),
    }

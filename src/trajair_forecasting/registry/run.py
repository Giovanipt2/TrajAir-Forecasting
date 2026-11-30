"""The run registry: one folder per run, written only through :class:`RunRecord` (step 0.5).

Every training path (physics, classical and networks) records its run in
``runs/<experiment>/<model>/seed_<k>/`` with the layout of EXECUTION_PLAN §4.4::

    config.yaml                  full resolved RunConfig
    meta.json                    identity, environment, data, model card, training, profile, test
    history.csv                  one row per epoch (networks) / one row (classical)
    checkpoints/best.pt          networks only (written by the checkpointer, step 0.6)
    checkpoints/last.pt          networks only, not in git
    eval/<split>/metrics.json
    predictions/<split>.parquet  not in git
    figures/<name>.png
    train.log

Every file is written atomically (§4.5). Creating a :class:`RunRecord` starts a new run;
:func:`load_run` opens an existing one (to resume it, evaluate it or read it) without
changing anything.
"""

import io
import json
import shlex
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from trajair_forecasting.config import RunConfig, config_hash, from_yaml, to_yaml
from trajair_forecasting.registry.checkpoint import CHECKPOINT_DIRNAME
from trajair_forecasting.utils.env import git_info, machine_info
from trajair_forecasting.utils.io import (
    append_csv_row,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
)

if TYPE_CHECKING:
    import torch
    from matplotlib.figure import Figure

DEFAULT_RUNS_ROOT = Path("runs")
"""Root folder of all runs, relative to the working directory (the repository)."""

RUN_STATUSES: tuple[str, ...] = ("running", "completed", "failed")
"""Possible values of ``meta.json``'s ``status``."""

SPLITS: tuple[str, ...] = ("val", "test")
"""Splits a run can be evaluated on."""

META_FIELDS: tuple[str, ...] = (
    # identity
    "experiment",
    "model",
    "family",
    "seed",
    "config_hash",
    "status",
    "created_at",
    "finished_at",
    "command",
    "git_commit",
    "git_dirty",
    # environment
    "machine",
    "device",
    "python",
    "torch",
    "numpy",
    # data
    "data_fingerprint",
    "n_train",
    "n_val",
    "features",
    "ground_filter",
    # model card
    "n_params",
    "checkpoint_bytes",
    "flops_per_sample",
    "flops_method",
    # training
    "epochs_run",
    "best_epoch",
    "best_val_ade",
    "stopped_by",
    "train_time_s",
    # profile (block added by `trajair profile`, step 3.2)
    "profile",
    # test
    "test_evaluated_at",
    # tuning (light runs of Optuna trials, step 2.3)
    "trial_number",
)
"""Every key of ``meta.json`` (§4.4); unknown keys are refused by :meth:`RunRecord.update_meta`."""


def run_dir_for(
    experiment: str, model: str, seed: int, runs_root: Path = DEFAULT_RUNS_ROOT
) -> Path:
    """Return the folder of a run.

    Args:
        experiment: Experiment name.
        model: Model name.
        seed: Seed of the run.
        runs_root: Root folder of all runs.

    Returns:
        ``<runs_root>/<experiment>/<model>/seed_<seed>``.
    """
    return Path(runs_root) / experiment / model / f"seed_{seed}"


def prediction_columns(n_points: int) -> list[str]:
    """Return the coordinate columns of a predictions table.

    Args:
        n_points: Number of predicted points (12 in the main protocol).

    Returns:
        ``["x01", "y01", "z01", ..., "x12", "y12", "z12"]`` for 12 points.
    """
    return [f"{axis}{j:02d}" for j in range(1, n_points + 1) for axis in "xyz"]


def _now() -> str:
    """Return the current UTC time as an ISO 8601 string with seconds.

    Returns:
        For example ``"2026-11-28T14:05:31+00:00"``.
    """
    return datetime.now(UTC).isoformat(timespec="seconds")


def _default_command() -> str:
    """Return the command line of the current process, with the program's short name.

    Returns:
        For example ``"trajair train --experiment main --models gru --seeds 1"``.
    """
    return shlex.join([Path(sys.argv[0]).name, *sys.argv[1:]])


class RunRecord:
    """Writer (and reader) of one run folder.

    Creating a ``RunRecord`` starts a new run: it creates the folder and writes
    ``config.yaml`` and the initial ``meta.json`` (status ``running``). Use
    :func:`load_run` to open an existing run instead.

    Attributes:
        run_dir: The run folder.
        config: The run's resolved configuration.
    """

    def __init__(
        self,
        experiment: str,
        model: str,
        seed: int,
        config: RunConfig,
        *,
        runs_root: Path = DEFAULT_RUNS_ROOT,
        run_dir: Path | None = None,
        device: "torch.device | str | None" = None,
        command: str | None = None,
        overwrite: bool = False,
    ) -> None:
        """Start a new run.

        Args:
            experiment: Experiment name; must match ``config``.
            model: Model name; must match ``config``.
            seed: Seed of the run; must match ``config``.
            config: Resolved run configuration.
            runs_root: Root folder of all runs (ignored when ``run_dir`` is given).
            run_dir: Explicit run folder, used by Optuna light runs
                (``runs/optuna_<model>/trial_<nnn>``); defaults to ``run_dir_for(...)``.
            device: Device used by the run, recorded in ``meta.json``.
            command: Command line recorded in ``meta.json``; defaults to the current one.
            overwrite: Delete an existing folder of the same run first. Only the
                checkpointer passes it (restart after a crash before the first epoch, or
                ``--force`` asked by a human).

        Raises:
            ValueError: If ``experiment``, ``model`` or ``seed`` disagree with ``config``.
            FileExistsError: If the run folder already exists and ``overwrite`` is false.
        """
        expected = (config.experiment.name, config.model.name, config.seed)
        if (experiment, model, seed) != expected:
            raise ValueError(
                f"run ({experiment}, {model}, {seed}) does not match its config {expected}"
            )
        resolved_dir = (
            Path(run_dir)
            if run_dir is not None
            else run_dir_for(experiment, model, seed, runs_root)
        )
        if resolved_dir.exists():
            if not overwrite:
                raise FileExistsError(f"run folder already exists: {resolved_dir}")
            shutil.rmtree(resolved_dir)
        resolved_dir.mkdir(parents=True)

        self.run_dir = resolved_dir
        self.config = config
        self._meta: dict[str, Any] = dict.fromkeys(META_FIELDS)
        self._meta.update(
            experiment=experiment,
            model=model,
            family=config.model.family,
            seed=seed,
            config_hash=config_hash(config),
            status="running",
            created_at=_now(),
            command=_default_command() if command is None else command,
            features=list(config.data.features),
            ground_filter=config.data.ground_filter,
            **git_info(),
            **machine_info(device),
        )
        atomic_write_text(self.run_dir / "config.yaml", to_yaml(config))
        atomic_write_json(self.meta_path, self._meta)

    @classmethod
    def open(cls, run_dir: Path) -> "RunRecord":
        """Open an existing run folder without modifying it.

        Args:
            run_dir: Folder containing ``config.yaml`` and ``meta.json``.

        Returns:
            A record attached to the folder.

        Raises:
            FileNotFoundError: If ``config.yaml`` or ``meta.json`` is missing.
        """
        record = cls.__new__(cls)
        record.run_dir = Path(run_dir)
        record.config = from_yaml((record.run_dir / "config.yaml").read_text(encoding="utf-8"))
        record._meta = json.loads(record.meta_path.read_text(encoding="utf-8"))
        return record

    @property
    def meta_path(self) -> Path:
        """Path of ``meta.json``."""
        return self.run_dir / "meta.json"

    @property
    def history_path(self) -> Path:
        """Path of ``history.csv``."""
        return self.run_dir / "history.csv"

    @property
    def checkpoint_dir(self) -> Path:
        """Folder of ``best.pt`` and ``last.pt`` (networks only)."""
        return self.run_dir / CHECKPOINT_DIRNAME

    @property
    def meta(self) -> dict[str, Any]:
        """A copy of the current ``meta.json`` content."""
        return json.loads(json.dumps(self._meta))

    @property
    def status(self) -> str:
        """The run's status: ``running``, ``completed`` or ``failed``."""
        return self._meta["status"]

    def update_meta(self, **fields: Any) -> None:
        """Set ``meta.json`` fields and rewrite the file.

        Args:
            **fields: Values to set; keys must be in ``META_FIELDS``.

        Raises:
            KeyError: If a key is not a ``meta.json`` field.
            ValueError: If ``status`` is set to an unknown value.
        """
        unknown = sorted(set(fields) - set(META_FIELDS))
        if unknown:
            raise KeyError(f"unknown meta.json field(s) {unknown}")
        if "status" in fields and fields["status"] not in RUN_STATUSES:
            raise ValueError(f"status must be one of {list(RUN_STATUSES)}, got {fields['status']}")
        self._meta.update(fields)
        atomic_write_json(self.meta_path, self._meta)

    def log_epoch(self, **metrics: Any) -> None:
        """Append one row to ``history.csv``.

        The first row fixes the columns (for networks, the §4.4 list: ``epoch, lr,
        train_loss, val_loss, ...``); later rows must have the same columns.

        Args:
            **metrics: Values of the row; must include ``epoch``.

        Raises:
            ValueError: If ``epoch`` is missing or the columns differ from the file's.
        """
        if "epoch" not in metrics:
            raise ValueError("a history row needs an 'epoch' value")
        append_csv_row(self.history_path, metrics)

    def read_history(self) -> pd.DataFrame:
        """Read ``history.csv``.

        Returns:
            One row per logged epoch (empty if nothing was logged yet).
        """
        if not self.history_path.exists():
            return pd.DataFrame()
        return pd.read_csv(self.history_path)

    def log(self, message: str) -> None:
        """Print a message and append it, timestamped, to ``train.log``.

        Args:
            message: Text of the log line.
        """
        line = f"{_now()} {message}"
        print(line)
        with (self.run_dir / "train.log").open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def save_figure(self, name: str, fig: "Figure", close: bool = True) -> Path:
        """Save a matplotlib figure as ``figures/<name>.png``.

        Args:
            name: File name without folder, for example ``"val_windows_epoch_005"``; the
                ``.png`` suffix is added if missing.
            fig: Figure to save.
            close: Close the figure after saving, to free memory during long trainings.

        Returns:
            Path of the written image.

        Raises:
            ValueError: If ``name`` contains a folder.
        """
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError(f"figure name must be a plain file name, got '{name}'")
        filename = name if name.endswith(".png") else f"{name}.png"
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", bbox_inches="tight")
        path = self.run_dir / "figures" / filename
        atomic_write_bytes(path, buffer.getvalue())
        if close:
            import matplotlib.pyplot as plt

            plt.close(fig)
        return path

    def write_metrics(self, split: str, metrics: dict[str, Any]) -> Path:
        """Write ``eval/<split>/metrics.json``; a test evaluation also stamps ``meta.json``.

        The test lock (§4.6) is enforced by the evaluation command before calling this.

        Args:
            split: ``"val"`` or ``"test"``.
            metrics: Metrics with the §4.4 schema.

        Returns:
            Path of the written file.

        Raises:
            ValueError: If ``split`` is unknown.
        """
        _check_split(split)
        path = self.run_dir / "eval" / split / "metrics.json"
        atomic_write_json(path, metrics)
        if split == "test":
            self.update_meta(test_evaluated_at=_now())
        return path

    def read_metrics(self, split: str) -> dict[str, Any] | None:
        """Read ``eval/<split>/metrics.json``.

        Args:
            split: ``"val"`` or ``"test"``.

        Returns:
            The metrics, or ``None`` if the run was not evaluated on that split.

        Raises:
            ValueError: If ``split`` is unknown.
        """
        _check_split(split)
        path = self.run_dir / "eval" / split / "metrics.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def write_predictions(self, split: str, predictions: pd.DataFrame) -> Path:
        """Write ``predictions/<split>.parquet`` (absolute positions, km, float32).

        Args:
            split: ``"val"`` or ``"test"``.
            predictions: One row per window with the columns ``window_id`` and
                ``x01, y01, z01, ..., x12, y12, z12``, in that order.

        Returns:
            Path of the written file.

        Raises:
            ValueError: If ``split`` is unknown, the columns are not the expected ones,
                or a ``window_id`` is repeated.
        """
        _check_split(split)
        n_points = self.config.data.pred_horizon // self.config.data.pred_step
        coords = prediction_columns(n_points)
        expected = ["window_id", *coords]
        if list(predictions.columns) != expected:
            raise ValueError(
                f"predictions must have the columns window_id, {coords[0]} ... {coords[-1]} "
                f"({len(expected)} in order), got {list(predictions.columns)[:5]}..."
            )
        if predictions["window_id"].duplicated().any():
            raise ValueError("predictions contain repeated window_id values")
        table = predictions.astype(dict.fromkeys(coords, "float32"))
        buffer = io.BytesIO()
        table.to_parquet(buffer, index=False)
        path = self.run_dir / "predictions" / f"{split}.parquet"
        atomic_write_bytes(path, buffer.getvalue())
        return path

    def finish(self, status: str) -> None:
        """Close the run: set its final status and ``finished_at``.

        Args:
            status: ``"completed"`` or ``"failed"``.

        Raises:
            ValueError: If ``status`` is not a final status.
        """
        if status not in ("completed", "failed"):
            raise ValueError(f"final status must be 'completed' or 'failed', got '{status}'")
        self.update_meta(status=status, finished_at=_now())


def _check_split(split: str) -> None:
    """Check that a split name is valid.

    Args:
        split: Split name.

    Raises:
        ValueError: If the split is not one of ``SPLITS``.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {list(SPLITS)}, got '{split}'")


def load_run(path: Path) -> RunRecord:
    """Open an existing run folder (to resume, evaluate or read it) without modifying it.

    Args:
        path: Run folder.

    Returns:
        The run's record.

    Raises:
        FileNotFoundError: If the folder has no ``config.yaml`` or ``meta.json``.
    """
    return RunRecord.open(path)


def list_runs(experiment: str, runs_root: Path = DEFAULT_RUNS_ROOT) -> list[Path]:
    """List the run folders of an experiment.

    Args:
        experiment: Experiment name.
        runs_root: Root folder of all runs.

    Returns:
        Folders ``<runs_root>/<experiment>/<model>/seed_<k>`` that contain a
        ``meta.json``, sorted by model name and then by seed number.
    """
    base = Path(runs_root) / experiment
    if not base.is_dir():
        return []
    runs = [path.parent for path in base.glob("*/seed_*/meta.json")]
    return sorted(runs, key=lambda path: (path.parent.name, _seed_number(path)))


def _seed_number(run_dir: Path) -> int:
    """Return the seed number of a run folder, for numeric sorting.

    Args:
        run_dir: Folder named ``seed_<k>``.

    Returns:
        ``k``, or -1 if the name does not end with a number.
    """
    suffix = run_dir.name.removeprefix("seed_")
    return int(suffix) if suffix.isdigit() else -1

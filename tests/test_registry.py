"""Tests of the run registry (EXECUTION_PLAN step 0.5)."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from trajair_forecasting.config import RunConfig, config_hash, load_run_config
from trajair_forecasting.registry.run import (
    META_FIELDS,
    RunRecord,
    list_runs,
    load_run,
    prediction_columns,
    run_dir_for,
)

REPO_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
"""The repository's real configuration folder."""


def run_config(model: str = "gru", seed: int = 1) -> RunConfig:
    """Build a real run configuration of the main experiment.

    Args:
        model: Model name.
        seed: Seed of the run.

    Returns:
        The run configuration.
    """
    return load_run_config("main", model, seed, REPO_CONFIG_DIR)


def start_run(runs_root: Path, model: str = "gru", seed: int = 1, **kwargs: Any) -> RunRecord:
    """Start a run of the main experiment under a temporary runs root.

    Args:
        runs_root: Temporary root folder of the runs.
        model: Model name.
        seed: Seed of the run.
        **kwargs: Extra keyword arguments of :class:`RunRecord`.

    Returns:
        The new run record.
    """
    return RunRecord("main", model, seed, run_config(model, seed), runs_root=runs_root, **kwargs)


def fake_predictions(n_windows: int = 4, n_points: int = 12) -> pd.DataFrame:
    """Build a predictions table with the §4.4 schema (float64 values, to test the cast).

    Args:
        n_windows: Number of rows.
        n_points: Number of predicted points per window.

    Returns:
        The predictions table.
    """
    rng = np.random.default_rng(0)
    table = pd.DataFrame(
        rng.normal(size=(n_windows, 3 * n_points)), columns=prediction_columns(n_points)
    )
    table.insert(0, "window_id", [f"7days1/train/1/10620674/{t}" for t in range(n_windows)])
    return table


def small_figure() -> Figure:
    """Build a tiny matplotlib figure.

    Returns:
        A figure with one line plot.
    """
    fig = Figure(figsize=(2, 2))
    fig.add_subplot().plot([0, 1], [0, 1])
    return fig


def test_fake_training_loop_produces_a_complete_run_folder(tmp_path: Path) -> None:
    """A fake training loop through RunRecord yields the §4.4 layout (checkpoints aside)."""
    record = start_run(tmp_path, device="cpu", command="trajair train --models gru")
    for epoch in range(1, 4):
        record.log_epoch(epoch=epoch, lr=1.0e-3, train_loss=1.0 / epoch, val_ade=2.0 / epoch)
        record.log(f"epoch {epoch} done")
    record.save_figure("val_windows_epoch_003", small_figure())
    record.write_metrics("val", {"split": "val", "checkpoint": "best", "overall": {"ade": 0.6}})
    record.write_predictions("val", fake_predictions())
    record.update_meta(epochs_run=3, best_epoch=3, best_val_ade=0.67, stopped_by="max_epochs")
    record.finish("completed")

    run_dir = tmp_path / "main" / "gru" / "seed_1"
    files = sorted(str(path.relative_to(run_dir)) for path in run_dir.rglob("*") if path.is_file())
    assert files == [
        "config.yaml",
        "eval/val/metrics.json",
        "figures/val_windows_epoch_003.png",
        "history.csv",
        "meta.json",
        "predictions/val.parquet",
        "train.log",
    ]
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["status"] == "completed"
    assert meta["finished_at"] is not None
    assert meta["best_epoch"] == 3
    assert len(record.read_history()) == 3
    assert len((run_dir / "train.log").read_text().splitlines()) == 3


def test_initial_meta_has_every_field(tmp_path: Path) -> None:
    """meta.json starts with every §4.4 key, identity and environment filled in."""
    config = run_config()
    record = start_run(tmp_path, device="cpu", command="trajair train")

    meta = json.loads(record.meta_path.read_text())
    assert list(meta) == list(META_FIELDS)
    assert meta["experiment"] == "main"
    assert meta["model"] == "gru"
    assert meta["family"] == "deep"
    assert meta["seed"] == 1
    assert meta["config_hash"] == config_hash(config)
    assert meta["status"] == "running"
    assert meta["command"] == "trajair train"
    assert meta["device"] == "cpu"
    assert meta["features"] == ["dpos", "pos", "wind"]
    assert meta["created_at"] is not None
    assert meta["finished_at"] is None
    assert meta["n_params"] is None


def test_config_yaml_round_trips(tmp_path: Path) -> None:
    """config.yaml holds the full resolved configuration."""
    record = start_run(tmp_path)

    assert load_run(record.run_dir).config == run_config()


def test_history_appends_rows(tmp_path: Path) -> None:
    """Each log_epoch call appends one row with the first row's columns."""
    record = start_run(tmp_path)
    record.log_epoch(epoch=1, val_ade=0.9, is_best=True)
    record.log_epoch(epoch=2, val_ade=0.8, is_best=True)

    history = record.read_history()
    assert list(history.columns) == ["epoch", "val_ade", "is_best"]
    assert history["epoch"].tolist() == [1, 2]

    with pytest.raises(ValueError, match="epoch"):
        record.log_epoch(val_ade=0.7)


def test_finish_sets_the_status(tmp_path: Path) -> None:
    """A finished run records its final status and time; only final statuses are accepted."""
    record = start_run(tmp_path)

    with pytest.raises(ValueError, match="final status"):
        record.finish("running")
    record.finish("failed")

    meta = load_run(record.run_dir).meta
    assert meta["status"] == "failed"
    assert meta["finished_at"] is not None


def test_update_meta_refuses_unknown_fields(tmp_path: Path) -> None:
    """A misspelt meta.json field raises instead of being written."""
    record = start_run(tmp_path)

    with pytest.raises(KeyError, match="best_val_Ade"):
        record.update_meta(best_val_Ade=0.5)
    with pytest.raises(ValueError, match="status"):
        record.update_meta(status="done")


def test_existing_run_folder_is_protected(tmp_path: Path) -> None:
    """Starting a run whose folder exists raises unless overwrite is requested."""
    first = start_run(tmp_path)
    first.log_epoch(epoch=1, val_ade=0.9)

    with pytest.raises(FileExistsError):
        start_run(tmp_path)

    second = start_run(tmp_path, overwrite=True)
    assert not second.history_path.exists()
    assert second.status == "running"


def test_identity_must_match_the_config(tmp_path: Path) -> None:
    """experiment, model and seed must agree with the configuration."""
    with pytest.raises(ValueError, match="does not match"):
        RunRecord("main", "gru", 2, run_config("gru", 1), runs_root=tmp_path)


def test_load_run_reads_without_modifying(tmp_path: Path) -> None:
    """Opening a run gives the same config and meta and leaves the files untouched."""
    record = start_run(tmp_path)
    record.log_epoch(epoch=1, val_ade=0.9)
    before = {path: path.read_bytes() for path in record.run_dir.rglob("*") if path.is_file()}

    opened = load_run(record.run_dir)

    assert opened.config == record.config
    assert opened.meta == record.meta
    assert opened.read_history().equals(record.read_history())
    assert {path: path.read_bytes() for path in before} == before


def test_resumed_record_keeps_appending(tmp_path: Path) -> None:
    """A run opened with load_run continues the same history and meta."""
    start_run(tmp_path).log_epoch(epoch=1, val_ade=0.9)

    resumed = load_run(run_dir_for("main", "gru", 1, tmp_path))
    resumed.log_epoch(epoch=2, val_ade=0.8)
    resumed.finish("completed")

    assert resumed.read_history()["epoch"].tolist() == [1, 2]
    assert load_run(resumed.run_dir).status == "completed"


def test_write_predictions_checks_schema_and_casts_to_float32(tmp_path: Path) -> None:
    """Predictions need window_id + x01..z12 in order; values are stored as float32."""
    record = start_run(tmp_path)

    path = record.write_predictions("val", fake_predictions())
    stored = pd.read_parquet(path)
    assert stored.columns.tolist() == ["window_id", *prediction_columns(12)]
    assert (stored.dtypes.iloc[1:] == np.float32).all()

    with pytest.raises(ValueError, match="columns"):
        record.write_predictions("val", fake_predictions(n_points=11))
    duplicated = fake_predictions()
    duplicated.loc[1, "window_id"] = duplicated.loc[0, "window_id"]
    with pytest.raises(ValueError, match="repeated"):
        record.write_predictions("val", duplicated)


def test_test_metrics_stamp_the_evaluation_time(tmp_path: Path) -> None:
    """Writing test metrics records test_evaluated_at; validation metrics do not."""
    record = start_run(tmp_path)

    record.write_metrics("val", {"split": "val"})
    assert record.meta["test_evaluated_at"] is None
    record.write_metrics("test", {"split": "test"})

    assert record.meta["test_evaluated_at"] is not None
    assert record.read_metrics("test") == {"split": "test"}
    with pytest.raises(ValueError, match="split"):
        record.write_metrics("train", {})


def test_save_figure_rejects_paths(tmp_path: Path) -> None:
    """Figure names cannot point outside the figures folder."""
    record = start_run(tmp_path)

    with pytest.raises(ValueError, match="plain file name"):
        record.save_figure("../escape", small_figure())


def test_list_runs_sorts_by_model_then_seed_number(tmp_path: Path) -> None:
    """Runs are listed per model, with seeds in numeric order."""
    for model, seed in [("gru", 2), ("gru", 1), ("ridge", 1), ("gru", 3)]:
        start_run(tmp_path, model=model, seed=seed)
    (tmp_path / "main" / "gru" / "seed_9").mkdir()  # no meta.json: not a run

    runs = list_runs("main", runs_root=tmp_path)

    assert [(path.parent.name, path.name) for path in runs] == [
        ("gru", "seed_1"),
        ("gru", "seed_2"),
        ("gru", "seed_3"),
        ("ridge", "seed_1"),
    ]
    assert list_runs("abl_wind", runs_root=tmp_path) == []


def test_classical_run_records_its_family(tmp_path: Path) -> None:
    """A classical model's run has the same layout and its own family."""
    record = start_run(tmp_path, model="ridge")
    record.log_epoch(epoch=1, val_ade=1.2, fit_time_s=3.5)
    record.finish("completed")

    assert record.meta["family"] == "classical"
    assert record.read_history()["fit_time_s"].tolist() == [3.5]


def test_explicit_run_dir_writes_trial_folder(tmp_path: Path) -> None:
    """``RunRecord(..., run_dir=...)`` writes directly to the given folder (Optuna trials)."""
    trial_dir = tmp_path / "optuna_gru" / "trial_000"
    record = RunRecord("main", "gru", 1, run_config("gru", 1), run_dir=trial_dir)
    record.update_meta(trial_number=0)
    record.finish("completed")

    assert record.run_dir == trial_dir
    assert (trial_dir / "config.yaml").is_file()
    assert load_run(trial_dir).meta["trial_number"] == 0

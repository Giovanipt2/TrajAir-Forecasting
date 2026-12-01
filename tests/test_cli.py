"""Tests of the ``trajair`` command-line interface (EXECUTION_PLAN steps 0.2 and 0.8).

Tests that read configurations or runs work in a temporary folder that holds a copy of the
repository's ``configs/`` and an empty ``runs/``, used as the working directory.
"""

import re
import shutil
from pathlib import Path

import pytest
import yaml

from trajair_forecasting import cli
from trajair_forecasting.config import load_run_config
from trajair_forecasting.data.download import DataIntegrityError
from trajair_forecasting.registry.checkpoint import last_checkpoint_path
from trajair_forecasting.registry.run import RunRecord
from trajair_forecasting.registry.state import plan_runs

REPO_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
"""The repository's real configuration folder."""

SUBCOMMANDS: tuple[str, ...] = (
    "download-data",
    "prepare-data",
    "tune",
    "train",
    "evaluate",
    "ensemble",
    "profile",
    "aggregate",
    "figures",
)
"""Every subcommand of EXECUTION_PLAN §4.3."""


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Use a temporary working directory with a copy of the repository's configs.

    Args:
        tmp_path: Pytest temporary folder.
        monkeypatch: Pytest fixture used to change the working directory.

    Returns:
        The working directory.
    """
    shutil.copytree(REPO_CONFIG_DIR, tmp_path / "configs")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def set_main_lock(workdir: Path, unlocked: bool) -> None:
    """Set ``test_unlocked`` in the working directory's copy of ``main.yaml``.

    The lock tests must not depend on the repository's own lock state.

    Args:
        workdir: Working directory holding the copied ``configs/``.
        unlocked: Value to write.
    """
    main_file = workdir / "configs" / "experiments" / "main.yaml"
    text = re.sub(
        r"^test_unlocked: (true|false)",
        f"test_unlocked: {'true' if unlocked else 'false'}",
        main_file.read_text(),
        flags=re.MULTILINE,
    )
    main_file.write_text(text)


def start_run(model: str, seed: int) -> RunRecord:
    """Start a run of the main experiment in the working directory's ``runs/``.

    Args:
        model: Model name.
        seed: Seed of the run.

    Returns:
        The new run record.
    """
    return RunRecord("main", model, seed, load_run_config("main", model, seed))


def test_help_lists_every_subcommand(capsys: pytest.CaptureFixture[str]) -> None:
    """``trajair --help`` lists the eight subcommands of §4.3."""
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--help"])

    output = capsys.readouterr().out
    assert excinfo.value.code == 0
    assert all(command in output for command in SUBCOMMANDS)


def test_missing_subcommand_is_a_usage_error() -> None:
    """Running ``trajair`` without a subcommand exits with argparse's usage error code."""
    with pytest.raises(SystemExit) as excinfo:
        cli.main([])

    assert excinfo.value.code == 2


@pytest.mark.parametrize(
    "argv",
    [
        ["profile", "--experiment", "main"],
        ["aggregate", "--experiment", "main"],
        ["figures", "--experiment", "main"],
    ],
)
def test_stubs_say_not_implemented_and_fail(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    """Unimplemented subcommands print a notice with their step and exit with code 1."""
    assert cli.main(argv) == 1
    assert "not implemented yet (EXECUTION_PLAN step" in capsys.readouterr().err


def test_tune_unknown_model_fails(capsys: pytest.CaptureFixture[str]) -> None:
    """``trajair tune`` rejects models without a grid or Optuna search space."""
    assert cli.main(["tune", "--model", "unknown"]) == 1
    assert "no search space" in capsys.readouterr().err


def test_common_options_are_parsed() -> None:
    """Model-running subcommands accept --device, --force and --dry-run."""
    args = cli.build_parser().parse_args(
        ["train", "--experiment", "main", "--device", "mps", "--force", "--dry-run"]
    )

    assert (args.device, args.force, args.dry_run) == ("mps", True, True)
    assert cli.build_parser().parse_args(["tune", "--model", "gru"]).device == "auto"


def test_unknown_device_is_a_usage_error() -> None:
    """A device outside auto / cuda / mps / cpu is rejected by the parser."""
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["train", "--experiment", "main", "--device", "gpu"])

    assert excinfo.value.code == 2


def test_download_data_subcommand_is_registered() -> None:
    """``download-data`` parses and selects its handler."""
    args = cli.build_parser().parse_args(["download-data"])

    assert args.command == "download-data"
    assert callable(args.handler)


def test_download_data_returns_zero_on_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """A successful download/check gives exit code 0."""
    monkeypatch.setattr(cli, "download_data", lambda: [])

    assert cli.main(["download-data"]) == 0


def test_download_data_returns_one_on_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A failed check gives exit code 1 and an error message on stderr."""

    def failing_download() -> None:
        """Simulate a week that fails the integrity check."""
        raise DataIntegrityError("7days1: expected 233 train / 111 test, found 0 / 0")

    monkeypatch.setattr(cli, "download_data", failing_download)

    assert cli.main(["download-data"]) == 1
    assert "7days1: expected" in capsys.readouterr().err


def test_dry_run_of_a_fresh_experiment(workdir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Without runs, every run starts; deterministic models plan only one seed."""
    assert cli.main(["train", "--experiment", "main", "--dry-run"]) == 0

    output = capsys.readouterr().out
    assert "main/gru/seed_3" in output
    assert "main/ridge/seed_1" in output
    assert "main/ridge/seed_2" not in output
    assert output.strip().endswith("13 runs: 13 start")
    assert not (workdir / "runs").exists()


def test_dry_run_reports_skip_resume_and_conflict(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Completed, interrupted and reconfigured runs get their §4.5 action."""
    start_run("ridge", 1).finish("completed")
    interrupted = start_run("gru", 2)
    last_checkpoint_path(interrupted.run_dir).parent.mkdir(parents=True)
    last_checkpoint_path(interrupted.run_dir).write_bytes(b"")
    start_run("mlp", 1)
    mlp_file = workdir / "configs" / "models" / "mlp.yaml"
    content = yaml.safe_load(mlp_file.read_text())
    content["params"]["hidden_size"] += 1  # any change, whatever value tuning wrote
    mlp_file.write_text(yaml.safe_dump(content, sort_keys=False))

    argv = ["train", "--experiment", "main", "--models", "ridge", "gru", "mlp", "--dry-run"]
    assert cli.main(argv) == 0

    lines = capsys.readouterr().out.splitlines()
    assert any(line.split()[:2] == ["skip", "main/ridge/seed_1"] for line in lines)
    assert any(line.split()[:2] == ["resume", "main/gru/seed_2"] for line in lines)
    assert any(line.split()[:2] == ["conflict", "main/mlp/seed_1"] for line in lines)
    assert any(line.split()[:2] == ["start", "main/mlp/seed_2"] for line in lines)
    assert lines[-1] == "7 runs: 4 start, 1 skip, 1 resume, 1 conflict"


def test_force_turns_a_conflict_into_a_start(workdir: Path) -> None:
    """With --force, a reconfigured run is planned as a restart."""
    start_run("ridge", 1)
    ridge_file = workdir / "configs" / "models" / "ridge.yaml"
    cfg = yaml.safe_load(ridge_file.read_text())
    cfg["params"]["alpha"] = float(cfg["params"]["alpha"]) + 10.0
    ridge_file.write_text(yaml.safe_dump(cfg, sort_keys=False))

    assert [run.action for run in plan_runs("main", ["ridge"])] == ["conflict"]
    assert [run.action for run in plan_runs("main", ["ridge"], force=True)] == ["start"]


def test_dry_run_selects_models_and_seeds(workdir: Path) -> None:
    """--models and --seeds restrict the plan; repeated values are ignored."""
    planned = plan_runs("main", ["gru", "knn", "gru"], [2, 3, 2])

    assert [(run.model, run.seed) for run in planned] == [("gru", 2), ("gru", 3), ("knn", 2)]


def test_train_rejects_a_model_outside_the_experiment(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A model that is not part of the experiment is a clear error."""
    assert cli.main(["train", "--experiment", "main", "--models", "lstm", "--dry-run"]) == 1
    assert "lstm" in capsys.readouterr().err


def test_train_without_dry_run_is_not_implemented_yet(
    workdir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unimplemented model fails before touching data."""
    monkeypatch.delitem(cli.MODEL_CLASSES, "mlp", raising=False)
    assert cli.main(["train", "--experiment", "main", "--models", "mlp"]) == 1
    assert "not implemented yet" in capsys.readouterr().err
    assert not (workdir / "runs").exists()


def test_evaluate_test_split_is_locked(workdir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The test split is refused while the experiment has test_unlocked: false."""
    set_main_lock(workdir, unlocked=False)
    assert cli.main(["evaluate", "--experiment", "main", "--split", "test"]) == 1

    assert "locked" in capsys.readouterr().err


def test_evaluate_test_split_passes_the_lock_once_unlocked(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With test_unlocked: true the lock no longer refuses (here: no runs to evaluate)."""
    set_main_lock(workdir, unlocked=True)

    assert cli.main(["evaluate", "--experiment", "main", "--split", "test"]) == 1

    error = capsys.readouterr().err
    assert "locked" not in error
    assert "no runs found" in error


def test_prepare_data_prints_counts_per_week_and_split(
    workdir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``prepare-data`` builds (or finds) the cache of data.yaml and prints its counts."""
    summary = {
        "windows": {
            "train": {"7days1": 10, "all": 10},
            "val": {"7days1": 3, "all": 3},
            "test": {"7days1": 7, "all": 7},
        },
        "ground_filter_dropped": {"train/7days1": {"dropped": 1, "candidates": 21}},
        "validation": {"seed_used": 0, "attempts": 1, "window_share": {"7days1": 0.15}},
    }
    calls = []

    def fake_prepare(config, force=False):
        """Record the call and pretend the cache exists."""
        calls.append((config.train_skip, force))
        return workdir / "cache" / "abc", False

    monkeypatch.setattr(cli, "prepare_data", fake_prepare)
    monkeypatch.setattr(cli, "load_json", lambda cache_dir, name: summary)

    assert cli.main(["prepare-data", "--force"]) == 0

    output = capsys.readouterr().out
    assert calls == [(5, True)]
    assert "OK (cached)" in output and "train" in output and "1 of 21" in output


def test_tune_dry_run_trains_nothing(workdir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """``tune --dry-run`` describes the search without running it or writing files."""
    configs_before = sorted(p.read_text() for p in (workdir / "configs").rglob("*.yaml"))

    assert cli.main(["tune", "--model", "gru", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "nothing is trained" in out and "0 existing trials" in out
    assert cli.main(["tune", "--model", "knn", "--dry-run"]) == 0
    assert "12 combinations" in capsys.readouterr().out
    assert cli.main(["tune", "--model", "unknown", "--dry-run"]) == 1

    assert not (workdir / "runs").exists()
    assert sorted(p.read_text() for p in (workdir / "configs").rglob("*.yaml")) == configs_before

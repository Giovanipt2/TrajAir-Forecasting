"""Tests of the ensembles of trained runs (EXECUTION_PLAN step 2.6)."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from synthetic import CONFIG, write_synthetic_week
from test_cli import set_main_lock

from trajair_forecasting import cli
from trajair_forecasting.config import ConfigError
from trajair_forecasting.data.cache import load_window_set, prepare_data
from trajair_forecasting.evaluation.ensemble import (
    EnsembleSpec,
    ambiguity_decomposition,
    build_ensemble,
    combine,
    load_ensemble_specs,
    plan_ensemble,
)
from trajair_forecasting.evaluation.evaluate import positions_table

REPO_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
"""The repository's real configuration folder."""

SPEC = EnsembleSpec(name="ens_x", experiment="main", members=(("mlp", (1,)), ("gru", (1,))))
"""Two members, one run each."""


def test_weights_are_equal_per_model_then_per_seed() -> None:
    """Three MLP seeds share one model's weight; LightGBM's single run gets the other half."""
    spec = EnsembleSpec("ens", "main", (("mlp", (1, 2, 3)), ("lightgbm", (1,))))

    weighted = spec.weighted_runs()

    assert [(m, s) for m, s, _ in weighted] == [
        ("mlp", 1),
        ("mlp", 2),
        ("mlp", 3),
        ("lightgbm", 1),
    ]
    assert [w for _, _, w in weighted] == pytest.approx([1 / 6, 1 / 6, 1 / 6, 1 / 2])


def test_repository_definitions_hold_the_seven_ensembles() -> None:
    """configs/ensembles.yaml: six ensembles of main runs and the wind-free mirror.

    The six are 3 member sets x (seed 1, 3 seeds); ``ens_nowind_dl_lgbm_s123`` has the members
    of ``ens_dl_lgbm_s123`` taken from ``abl_wind``; the weights of each sum to 1.
    """
    specs = load_ensemble_specs(REPO_CONFIG_DIR / "ensembles.yaml")

    assert [s.name for s in specs] == [
        "ens_dl_s1",
        "ens_dl_s123",
        "ens_dl_lgbm_s1",
        "ens_dl_lgbm_s123",
        "ens_dl_lgbm_knn_s1",
        "ens_dl_lgbm_knn_s123",
        "ens_nowind_dl_lgbm_s123",
    ]
    by_name = {s.name: s for s in specs}
    nowind, mirror = by_name["ens_nowind_dl_lgbm_s123"], by_name["ens_dl_lgbm_s123"]
    assert nowind.experiment == "abl_wind" and nowind.members == mirror.members
    for spec in specs:
        assert spec.experiment == ("abl_wind" if spec is nowind else "main")
        assert sum(w for _, _, w in spec.weighted_runs()) == pytest.approx(1.0)
        seeds = {model: s for model, s in spec.members}
        expected = (1,) if spec.name.endswith("_s1") else (1, 2, 3)
        assert all(seeds[m] == expected for m in ("mlp", "gru", "transformer"))
        assert all(seeds.get(m, (1,)) == (1,) for m in ("lightgbm", "knn"))


@pytest.mark.parametrize(
    "content",
    [
        "experiment: main\nensembles: {e: {mlp: [1, 2]}}\nextra: 1\n",
        "experiment: main\nensembles: {Ens-1: {mlp: [1, 2]}}\n",
        "experiment: main\nensembles: {e: {mlp: []}}\n",
        "experiment: main\nensembles: {e: {mlp: [1, 1]}}\n",
        "experiment: main\nensembles: {e: {mlp: [true, 2]}}\n",
        "experiment: main\nensembles: {e: {mlp: [1]}}\n",
        "experiment: ''\nensembles: {e: {mlp: [1, 2]}}\n",
        "experiment: main\nensembles: {e: {experiment: '', members: {mlp: [1, 2]}}}\n",
        "experiment: main\nensembles: {e: {experiment: abl_wind, members: {}}}\n",
    ],
)
def test_malformed_definitions_are_refused(tmp_path: Path, content: str) -> None:
    """Unknown keys, bad names, empty or repeated seeds and one-run ensembles are refused."""
    path = tmp_path / "ensembles.yaml"
    path.write_text(content)

    with pytest.raises(ConfigError):
        load_ensemble_specs(path)


def test_ambiguity_decomposition_is_exact() -> None:
    """MSE(ensemble) = weighted MSE of the members - diversity; identical members: 0 diversity."""
    rng = np.random.default_rng(0)
    predictions = rng.normal(size=(4, 50, 12, 3))
    truth = rng.normal(size=(50, 12, 3))
    weights = rng.random(4)
    weights /= weights.sum()

    parts = ambiguity_decomposition(predictions, weights, truth)

    assert parts["mse_ensemble_km2"] == pytest.approx(
        parts["mse_members_km2"] - parts["diversity_km2"], rel=1e-12
    )
    assert parts["ade_ensemble_km"] < parts["ade_members_km"]
    same = ambiguity_decomposition(np.stack([truth + 0.5] * 3), np.full(3, 1 / 3), truth)
    assert same["diversity_km2"] == pytest.approx(0.0, abs=1e-12)
    assert same["ade_ensemble_km"] == pytest.approx(same["ade_members_km"])
    assert combine(predictions, weights).shape == (50, 12, 3)


def _member(
    runs_root: Path, model: str, ids: np.ndarray, positions: np.ndarray, fingerprint: str
) -> Path:
    """Write a completed member run with validation predictions.

    Args:
        runs_root: Root folder of the runs.
        model: Model name (the run is ``main/<model>/seed_1``).
        ids: Window ids.
        positions: Predicted positions ``(N, T, 3)``.
        fingerprint: The run's data fingerprint.

    Returns:
        The run folder.
    """
    run_dir = runs_root / "main" / model / "seed_1"
    (run_dir / "predictions").mkdir(parents=True)
    meta = {
        "status": "completed",
        "data_fingerprint": fingerprint,
        "config_hash": f"hash_{model}",
        "n_params": 10,
        "train_time_s": 1.5,
    }
    (run_dir / "meta.json").write_text(json.dumps(meta))
    positions_table(ids, positions).to_parquet(run_dir / "predictions" / "val.parquet")
    return run_dir


@pytest.fixture
def members(tmp_path: Path) -> dict[str, Path]:
    """Two members on the synthetic week, 0.1 km on either side of the truth in x.

    Returns:
        The roots (``runs``, ``ensembles``, ``cache``) and the two run folders.
    """
    data_root = write_synthetic_week(tmp_path / "data")
    cache_dir, _ = prepare_data(CONFIG, data_root, tmp_path / "cache")
    val = load_window_set(cache_dir, "val")
    ids = val.meta["window_id"].to_numpy()
    shift = np.array([0.1, 0.0, 0.0], dtype=np.float32)
    runs = tmp_path / "runs"
    return {
        "runs": runs,
        "ensembles": tmp_path / "runs" / "ensembles",
        "cache": tmp_path / "cache",
        "mlp": _member(runs, "mlp", ids, val.P_true + shift, cache_dir.name),
        "gru": _member(runs, "gru", ids, val.P_true - shift, cache_dir.name),
    }


def _build(members: dict[str, Path], spec: EnsembleSpec = SPEC) -> dict:
    """Build ``spec`` on validation with the fixture's folders."""
    return build_ensemble(
        spec,
        "val",
        runs_root=members["runs"],
        ensembles_root=members["ensembles"],
        cache_root=members["cache"],
    )


def test_build_averages_the_members_and_writes_the_folder(members: dict[str, Path]) -> None:
    """Errors of +0.1 and -0.1 km cancel: ADE 0, members' MSE 0.01 = diversity 0.01."""
    assert plan_ensemble(SPEC, "val", members["runs"], members["ensembles"]).action == "build"

    metrics = _build(members)

    assert metrics["checkpoint"] == "ensemble"
    assert metrics["overall"]["ade"] == pytest.approx(0.0, abs=1e-6)
    ambiguity = metrics["ambiguity"]
    assert ambiguity["mse_members_km2"] == pytest.approx(0.01, rel=1e-4)
    assert ambiguity["diversity_km2"] == pytest.approx(0.01, rel=1e-4)
    assert [m["run"] for m in ambiguity["members"]] == ["main/mlp/seed_1", "main/gru/seed_1"]
    assert all(m["ade_km"] == pytest.approx(0.1, rel=1e-4) for m in ambiguity["members"])

    out = members["ensembles"] / "ens_x"
    meta = json.loads((out / "meta.json").read_text())
    assert meta["n_members"] == 2 and meta["n_params"] == 20 and meta["train_time_s"] == 3.0
    assert [m["weight"] for m in meta["members"]] == [0.5, 0.5]
    assert meta["test_evaluated_at"] is None
    assert (out / "eval" / "val" / "metrics.json").is_file()
    assert (out / "predictions" / "val.parquet").is_file()


def test_rebuilding_keeps_meta_and_a_new_composition_is_refused(
    members: dict[str, Path],
) -> None:
    """Same members: meta.json untouched; a member with another config: conflict."""
    _build(members)
    meta_path = members["ensembles"] / "ens_x" / "meta.json"
    before = meta_path.read_bytes()
    assert plan_ensemble(SPEC, "val", members["runs"], members["ensembles"]).action == "rebuild"

    _build(members)
    assert meta_path.read_bytes() == before

    gru_meta = json.loads((members["gru"] / "meta.json").read_text())
    gru_meta["config_hash"] = "another"
    (members["gru"] / "meta.json").write_text(json.dumps(gru_meta))
    assert plan_ensemble(SPEC, "val", members["runs"], members["ensembles"]).action == "conflict"
    with pytest.raises(ValueError, match="new name"):
        _build(members)


def test_missing_or_inconsistent_members_are_refused(members: dict[str, Path]) -> None:
    """No predictions, an unfinished member or other data: refused with a clear message."""
    (members["gru"] / "predictions" / "val.parquet").unlink()
    assert plan_ensemble(SPEC, "val", members["runs"], members["ensembles"]).action == "missing"
    with pytest.raises(FileNotFoundError, match="trajair evaluate"):
        _build(members)

    shutil.rmtree(members["gru"])
    assert plan_ensemble(SPEC, "val", members["runs"], members["ensembles"]).action == "missing"
    meta = json.loads((members["mlp"] / "meta.json").read_text())
    for field, value, message in (
        ("status", "running", "not completed"),
        ("data_fingerprint", "other", "different data"),
    ):
        _member(members["runs"], "gru", np.array([]), np.zeros((0, 12, 3)), "x")
        changed = {**meta, field: value}
        (members["gru"] / "meta.json").write_text(json.dumps(changed))
        with pytest.raises(ValueError, match=message):
            _build(members)
        shutil.rmtree(members["gru"])


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Use a temporary working directory with a copy of the repository's configs."""
    shutil.copytree(REPO_CONFIG_DIR, tmp_path / "configs")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_cli_refuses_the_locked_test_split_and_unknown_names(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``ensemble --split test`` follows main's lock; unknown ensemble names are refused."""
    set_main_lock(workdir, unlocked=False)
    assert cli.main(["ensemble", "--split", "test"]) == 1
    assert "locked" in capsys.readouterr().err

    assert cli.main(["ensemble", "--names", "ens_nope"]) == 1
    assert "unknown ensembles" in capsys.readouterr().err


def test_cli_dry_run_writes_nothing(workdir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Without member runs every ensemble is reported as missing, and nothing is written."""
    assert cli.main(["ensemble", "--dry-run"]) == 0

    out = capsys.readouterr().out
    assert out.count("missing") == 7 and "main/knn/seed_1" in out
    assert "abl_wind/lightgbm/seed_1" in out
    assert not (workdir / "runs").exists()


def test_an_ensemble_can_name_its_own_experiment(tmp_path: Path) -> None:
    """``{experiment, members}`` overrides the file's default experiment for one ensemble."""
    path = tmp_path / "ensembles.yaml"
    path.write_text(
        "experiment: main\n"
        "ensembles:\n"
        "  a: {mlp: [1, 2]}\n"
        "  b: {experiment: abl_wind, members: {mlp: [1], gru: [1]}}\n"
    )

    a, b = load_ensemble_specs(path)

    assert (a.experiment, a.members) == ("main", (("mlp", (1, 2)),))
    assert (b.experiment, b.members) == ("abl_wind", (("mlp", (1,)), ("gru", (1,))))

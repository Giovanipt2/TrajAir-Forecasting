"""Tests of the scene-bootstrap intervals (EXECUTION_PLAN step 3.5)."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from synthetic import CONFIG, write_synthetic_week

from trajair_forecasting import cli
from trajair_forecasting.data.cache import load_window_set, prepare_data
from trajair_forecasting.evaluation.evaluate import positions_table
from trajair_forecasting.evaluation.intervals import (
    BEST_ENSEMBLE,
    SceneBootstrap,
    ablation_gains,
    comparison_pairs,
    comparisons_table,
    load_errors,
    main_intervals,
    scenes_of,
)

REPO_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
"""The repository's real configuration folder."""


def test_scenes_and_a_constant_value_have_a_degenerate_interval() -> None:
    """The scene is ``week/split/scene``; a constant value has a zero-width interval."""
    ids = np.array([f"7days1/test/{s}/1/{t}" for s in range(10) for t in range(5)])
    assert scenes_of(ids[:2]).tolist() == ["7days1/test/0", "7days1/test/0"]

    bootstrap = SceneBootstrap(ids, n_resamples=200)

    assert bootstrap.n_scenes == 10
    assert bootstrap.interval(np.full(len(ids), 0.3)) == pytest.approx((0.3, 0.3, 0.3))


def test_interval_contains_the_mean_and_resamples_whole_scenes() -> None:
    """Scene-level noise widens the interval; window-level noise inside scenes does not."""
    ids = np.array([f"w/test/{s}/1/{t}" for s in range(40) for t in range(50)])
    rng = np.random.default_rng(1)
    per_scene = np.repeat(rng.normal(0, 0.1, 40), 50)
    within = np.tile(rng.normal(0, 0.1, 50), 40)  # same pattern in every scene: cancels out
    bootstrap = SceneBootstrap(ids, n_resamples=500)

    mean, low, high = bootstrap.interval(0.6 + per_scene)
    assert low < mean < high and high - low > 0.02
    _, low_w, high_w = bootstrap.interval(0.6 + within)
    assert high_w - low_w < 1e-9
    assert bootstrap.share_of_scenes(np.r_[-np.ones(1000), np.ones(1000)]) == pytest.approx(0.5)
    assert SceneBootstrap(ids, n_resamples=500).interval(0.6 + per_scene) == (mean, low, high)


def test_comparison_pairs_are_fixed_by_rule() -> None:
    """Best ensemble vs. best single model first; networks vs. LightGBM; wind-free pairs last."""
    pairs = comparison_pairs("mlp")

    assert pairs[0][:2] == (BEST_ENSEMBLE, "mlp")
    assert ("gru", "lightgbm") in [p[:2] for p in pairs]
    assert pairs[-1][:2] == ("abl_wind/transformer", "transformer")


def _write_run(
    root: Path,
    experiment: str,
    model: str,
    seed: int,
    positions: dict,
    fingerprint: str,
    ade: float,
) -> Path:
    """Write a completed run with predictions and metrics for the given splits."""
    run_dir = root / experiment / model / f"seed_{seed}"
    (run_dir / "predictions").mkdir(parents=True)
    meta = {
        "model": model,
        "seed": seed,
        "status": "completed",
        "family": "deep",
        "data_fingerprint": fingerprint,
    }
    (run_dir / "meta.json").write_text(json.dumps(meta))
    for split, (ids, values) in positions.items():
        positions_table(ids, values).to_parquet(run_dir / "predictions" / f"{split}.parquet")
        metrics = {
            "n_windows": len(ids),
            "overall": {"ade": ade, "fde": ade, "ade_horiz": ade, "err_z": 0.0},
        }
        (run_dir / "eval" / split).mkdir(parents=True, exist_ok=True)
        (run_dir / "eval" / split / "metrics.json").write_text(json.dumps(metrics))
    return run_dir


@pytest.fixture
def world(tmp_path: Path) -> dict:
    """Synthetic cache, MLP (2 seeds, ±0.1 km in x), LightGBM and the best ensemble."""
    data_root = write_synthetic_week(tmp_path / "data")
    cache_dir, _ = prepare_data(CONFIG, data_root, tmp_path / "cache")
    sets = {s: load_window_set(cache_dir, s) for s in ("val", "test")}
    shift = np.array([0.1, 0.0, 0.0], dtype=np.float32)
    runs = tmp_path / "runs"

    def positions(offset: np.ndarray) -> dict:
        return {s: (w.meta["window_id"].to_numpy(), w.P_true + offset) for s, w in sets.items()}

    _write_run(runs, "main", "mlp", 1, positions(shift), cache_dir.name, 0.1)
    _write_run(runs, "main", "mlp", 2, positions(-shift), cache_dir.name, 0.1)
    _write_run(runs, "main", "lightgbm", 1, positions(2 * shift), cache_dir.name, 0.2)
    ensemble = runs / "ensembles" / BEST_ENSEMBLE
    (ensemble / "predictions").mkdir(parents=True)
    (ensemble / "meta.json").write_text(
        json.dumps(
            {
                "experiment": "main",
                "members": [],
                "n_members": 3,
                "data_fingerprint": cache_dir.name,
            }
        )
    )
    for split, (ids, values) in positions(np.zeros(3, np.float32)).items():
        positions_table(ids, values).to_parquet(ensemble / "predictions" / f"{split}.parquet")
        (ensemble / "eval" / split).mkdir(parents=True)
        (ensemble / "eval" / split / "metrics.json").write_text(
            json.dumps(
                {
                    "n_windows": len(ids),
                    "overall": {"ade": 0.0, "fde": 0.0, "ade_horiz": 0.0, "err_z": 0.0},
                }
            )
        )
    return {
        "runs": runs,
        "ensembles": runs / "ensembles",
        "cache": tmp_path / "cache",
        "cache_dir": cache_dir,
        "sets": sets,
    }


def test_seed_errors_are_averaged_not_the_predictions(world: dict) -> None:
    """Seeds at +0.1 and −0.1 km: the error is 0.1 km (an ensemble of them would be 0)."""
    errors = load_errors(
        sorted((world["runs"] / "main" / "mlp").glob("seed_*")), "test", world["cache"]
    )

    assert errors.n_runs == 2
    assert errors.ade == pytest.approx(np.full(len(errors.ade), 0.1), abs=1e-5)
    assert errors.fde == pytest.approx(np.full(len(errors.fde), 0.1), abs=1e-5)


def test_main_intervals_and_comparisons(world: dict) -> None:
    """Intervals per candidate and split; ensemble − best single = −0.1 km, significant."""
    intervals, comparisons = main_intervals(
        world["runs"], world["ensembles"], world["cache"], n_resamples=200
    )

    test = intervals[intervals["split"] == "test"].set_index("name")
    assert set(test.index) == {"mlp", "lightgbm", BEST_ENSEMBLE}
    assert test.loc["lightgbm", "ade"] == pytest.approx(0.2, abs=1e-5)
    row = comparisons[(comparisons["split"] == "test") & (comparisons["a"] == BEST_ENSEMBLE)].iloc[
        0
    ]
    assert (
        row["b"] == "mlp"
        and row["delta_ade"] == pytest.approx(-0.1, abs=1e-5)
        and row["significant"]
    )
    mlp_vs_lgbm = comparisons[(comparisons["a"] == "mlp") & (comparisons["b"] == "lightgbm")]
    assert len(mlp_vs_lgbm) == 2  # validation and test


def test_ablation_gain_against_its_reference(world: dict) -> None:
    """An ablation at 0.05 km against an MLP reference at 0.1 km gains 0.05 km."""
    val = world["sets"]["val"]
    offset = np.array([0.05, 0.0, 0.0], dtype=np.float32)
    _write_run(
        world["runs"],
        "abl_x",
        "mlp",
        1,
        {"val": (val.meta["window_id"].to_numpy(), val.P_true + offset)},
        world["cache_dir"].name,
        0.05,
    )

    gains = ablation_gains(world["runs"], world["cache"], n_resamples=200)

    row = gains.set_index("experiment").loc["abl_x"]
    assert row["model"] == "mlp" and row["reference"] == "main/mlp"
    assert row["gain_km"] == pytest.approx(0.05, abs=1e-5) and row["significant"]
    assert row["share_scenes_improved"] == pytest.approx(1.0)


def test_cli_intervals_fails_cleanly_without_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without completed runs the command fails with a message and writes nothing."""
    shutil.copytree(REPO_CONFIG_DIR, tmp_path / "configs")
    monkeypatch.chdir(tmp_path)

    assert cli.main(["intervals"]) == 1
    assert "no completed run" in capsys.readouterr().err
    assert not (tmp_path / "results").exists()


def test_comparison_table_is_plain_ascii_for_pdflatex() -> None:
    """The Unicode minus of the labels becomes ``$-$``; significant differences are in bold."""
    rows = [
        {
            "split": split,
            "a": "gru",
            "b": "mlp",
            "comparison": "GRU − MLP",
            "delta_ade": delta,
            "delta_low": low,
            "delta_high": high,
            "share_scenes_a_better": 0.4,
        }
        for split, delta, low, high in (
            ("val", 0.006, -0.007, 0.019),
            ("test", 0.010, 0.005, 0.015),
        )
    ]
    table = comparisons_table(pd.DataFrame(rows))

    assert table.isascii()
    assert "GRU $-$ MLP" in table and "\\textbf{+0.010 [+0.005, +0.015]}" in table

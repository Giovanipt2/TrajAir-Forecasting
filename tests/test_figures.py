"""Tests of the report figures (EXECUTION_PLAN step 3.4)."""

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
from trajair_forecasting.viz.plots import BEST_ENSEMBLE, make_figures, select_flights, short_label

REPO_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
"""The repository's real configuration folder."""


def _metrics(ade: float) -> dict:
    """A test ``metrics.json`` derived from one ADE value."""
    return {
        "split": "test",
        "n_windows": 100,
        "overall": {"ade": ade, "fde": 2 * ade, "ade_horiz": ade, "err_z": 0.05},
        "by_horizon": {"ade": list(np.linspace(0.1, 2 * ade, 12))},
        "by_week": {"7days1": {"ade": ade, "fde": 2 * ade, "n": 100}},
        "by_traffic": {"alone": {"ade": ade + 0.01}, "with_traffic": {"ade": ade - 0.01}},
    }


@pytest.fixture
def roots(tmp_path: Path) -> dict[str, Path]:
    """Main runs and the best ensemble, with test predictions on the synthetic week."""
    data_root = write_synthetic_week(tmp_path / "data")
    cache_dir, _ = prepare_data(CONFIG, data_root, tmp_path / "cache")
    test = load_window_set(cache_dir, "test")
    ids = test.meta["window_id"].to_numpy()
    rng = np.random.default_rng(0)
    runs = tmp_path / "runs"
    members = []
    for model, seeds, ade in (
        ("constant_velocity", (1,), 1.8),
        ("lightgbm", (1,), 0.67),
        ("mlp", (1, 2), 0.66),
        ("gru", (1,), 0.68),
        ("transformer", (1,), 0.68),
    ):
        deep = model in ("mlp", "gru", "transformer")
        for seed in seeds:
            run_dir = runs / "main" / model / f"seed_{seed}"
            (run_dir / "eval" / "test").mkdir(parents=True)
            (run_dir / "predictions").mkdir()
            latency = {"cpu": {"batch_1_ms": 0.1 * len(model), "per_sample_1024_ms": 0.001}}
            meta = {
                "model": model,
                "seed": seed,
                "status": "completed",
                "family": "deep" if deep else "classical",
                "n_params": 100,
                "flops_per_sample": 200 if deep else None,
                "train_time_s": 1.0,
                "profile": {"latency_ms": latency},
            }
            (run_dir / "meta.json").write_text(json.dumps(meta))
            (run_dir / "eval" / "test" / "metrics.json").write_text(json.dumps(_metrics(ade)))
            noisy = test.P_true + rng.normal(scale=0.1, size=test.P_true.shape).astype(np.float32)
            positions_table(ids, noisy).to_parquet(run_dir / "predictions" / "test.parquet")
            if deep:
                history = pd.DataFrame(
                    {
                        "epoch": range(1, 6),
                        "train_ade": np.linspace(0.9, 0.5, 5),
                        "val_ade": np.linspace(0.9, 0.65, 5),
                    }
                )
                history.to_csv(run_dir / "history.csv", index=False)
            members.append({"run": f"main/{model}/seed_{seed}", "weight": 0.1, "config_hash": "h"})
    folder = runs / "ensembles" / BEST_ENSEMBLE
    (folder / "eval" / "test").mkdir(parents=True)
    (folder / "predictions").mkdir()
    meta = {
        "experiment": "main",
        "members": members,
        "n_members": len(members),
        "n_params": 600,
        "train_time_s": 6.0,
        "data_fingerprint": cache_dir.name,
    }
    (folder / "meta.json").write_text(json.dumps(meta))
    ambiguity = {
        "mse_members_km2": 1.1,
        "diversity_km2": 0.08,
        "mse_ensemble_km2": 1.02,
        "ade_members_km": 0.67,
        "ade_ensemble_km": 0.64,
    }
    (folder / "eval" / "test" / "metrics.json").write_text(
        json.dumps({**_metrics(0.64), "ambiguity": ambiguity})
    )
    positions_table(ids, test.P_true + 0.05).to_parquet(folder / "predictions" / "test.parquet")
    return {
        "runs": runs,
        "ensembles": runs / "ensembles",
        "cache": tmp_path / "cache",
        "figures": tmp_path / "figures",
        "results": tmp_path / "results",
        "cache_dir": cache_dir,
    }


def test_flights_are_chosen_by_rule_and_distinct(roots: dict[str, Path]) -> None:
    """Four kinds of the training figures plus the failure case: five distinct windows."""
    test = load_window_set(roots["cache_dir"], "test")
    ade = np.linspace(0.1, 3.0, len(test))

    flights = select_flights(test, ade)

    assert list(flights) == ["straight", "turning", "climbing", "descending", "failure"]
    assert len(set(flights.values())) == 5
    assert abs(ade[flights["failure"]] - np.quantile(ade, 0.99)) <= np.diff(ade).max() * 5
    assert select_flights(test, ade) == flights  # deterministic


def test_make_figures_writes_every_figure(roots: dict[str, Path]) -> None:
    """Results, training, ensemble and qualitative figures, as non-empty PNG files."""
    written = make_figures(
        "main",
        roots["runs"],
        roots["ensembles"],
        roots["cache"],
        roots["figures"],
        roots["results"],
    )

    relative = sorted(str(p.relative_to(roots["figures"])) for p in written)
    assert relative == sorted(
        [
            "results/error_by_horizon.png",
            "results/accuracy_vs_latency.png",
            "results/traffic.png",
            "training/learning_curves.png",
            "ensembles/decomposition.png",
            *(
                f"qualitative/{k}.png"
                for k in ("straight", "turning", "climbing", "descending", "failure")
            ),
            "qualitative/flights.png",
        ]
    )
    for path in written:
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_short_labels_for_crowded_axes() -> None:
    """Ensemble labels are shortened; model labels are kept."""
    assert (
        short_label("Ensemble: networks + LightGBM (3 seeds, no wind)")
        == "Ens. NN+LightGBM, 3 seeds, no wind"
    )
    assert short_label("LightGBM") == "LightGBM"


def test_cli_figures_fails_cleanly_without_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An experiment without completed runs is an error, and nothing is written."""
    shutil.copytree(REPO_CONFIG_DIR, tmp_path / "configs")
    monkeypatch.chdir(tmp_path)

    assert cli.main(["figures", "--experiment", "main"]) == 1
    assert "no completed run" in capsys.readouterr().err
    assert not (tmp_path / "report").exists()


def test_interval_figures_are_drawn_from_the_csv_files(roots: dict[str, Path]) -> None:
    """With the CSV files of ``trajair intervals``, the two interval figures are added."""
    results = roots["results"]
    results.mkdir()
    rows = [
        {
            "split": split,
            "a": "mlp",
            "b": "lightgbm",
            "comparison": "MLP − LightGBM",
            "delta_ade": delta,
            "delta_low": delta - 0.01,
            "delta_high": delta + 0.01,
        }
        for split, delta in (("val", -0.002), ("test", 0.001))
    ]
    pd.DataFrame(rows).to_csv(results / "main_comparisons.csv", index=False)
    gains = [
        {"experiment": e, "model": m, "gain_km": g, "gain_low": g - 0.01, "gain_high": g + 0.01}
        for e, m, g in (
            ("abl_wind", "mlp", 0.004),
            ("abl_hist60", "gru", -0.004),
            ("abl_rich_mlp", "mlp", -0.04),
        )
    ]
    pd.DataFrame(gains).to_csv(results / "ablations.csv", index=False)

    written = make_figures(
        "main", roots["runs"], roots["ensembles"], roots["cache"], roots["figures"], results
    )

    names = {str(p.relative_to(roots["figures"])) for p in written}
    assert {"results/comparisons.png", "ablations/ablations.png"} <= names

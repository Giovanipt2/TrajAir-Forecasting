"""Tests of the aggregation into CSV results and LaTeX tables (EXECUTION_PLAN step 3.3)."""

import json
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest

from trajair_forecasting import cli
from trajair_forecasting.evaluation.aggregate import (
    aggregate,
    collect_ensembles,
    collect_runs,
    ensemble_label,
    summarise,
)

REPO_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
"""The repository's real configuration folder."""

WEEKS = ("7days1", "7days2")
"""Weeks of the synthetic metrics."""


def _metrics(ade: float, split: str) -> dict:
    """Build a ``metrics.json`` whose errors are derived from one ADE value."""
    return {
        "split": split,
        "checkpoint": "best",
        "n_windows": 100,
        "overall": {"ade": ade, "fde": 2 * ade, "ade_horiz": 0.9 * ade, "err_z": 0.1},
        "by_horizon": {"ade": [ade] * 12},
        "by_week": {
            w: {"ade": ade + 0.01 * i, "fde": 2 * ade, "n": 50} for i, w in enumerate(WEEKS)
        },
        "by_traffic": {"alone": {"ade": ade + 0.02}, "with_traffic": {"ade": ade - 0.02}},
    }


def _profile(cpu_ms: float, mps_ms: float | None) -> dict:
    """Build a ``profile`` block with the given batch-1 latencies."""
    latency = {"cpu": {"batch_1_ms": cpu_ms, "batch_1024_ms": 1.024, "per_sample_1024_ms": 0.001}}
    if mps_ms is not None:
        latency["mps"] = {"batch_1_ms": mps_ms, "batch_1024_ms": 2.048, "per_sample_1024_ms": 0.002}
    return {"latency_ms": latency, "statistic": "median"}


def _run(root: Path, model: str, seed: int, ade: float, **meta: object) -> None:
    """Write a completed run of ``main`` with validation and test metrics."""
    run_dir = root / "main" / model / f"seed_{seed}"
    family = "deep" if model in ("mlp", "gru") else "classical"
    content = {
        "model": model,
        "seed": seed,
        "family": family,
        "status": "completed",
        "config_hash": f"h_{model}",
        "n_params": 1000,
        "flops_per_sample": 2000 if family == "deep" else None,
        "train_time_s": 10.0,
        "profile": _profile(0.1 * seed, 0.5 if family == "deep" else None),
        **meta,
    }
    (run_dir / "eval" / "val").mkdir(parents=True)
    (run_dir / "eval" / "test").mkdir(parents=True)
    (run_dir / "meta.json").write_text(json.dumps(content))
    (run_dir / "eval" / "val" / "metrics.json").write_text(json.dumps(_metrics(ade, "val")))
    (run_dir / "eval" / "test" / "metrics.json").write_text(
        json.dumps(_metrics(ade + 0.03, "test"))
    )


@pytest.fixture
def roots(tmp_path: Path) -> dict[str, Path]:
    """Two MLP seeds, one GRU run (no test), one LightGBM run and one ensemble of all four."""
    runs = tmp_path / "runs"
    _run(runs, "mlp", 1, 0.60)
    _run(runs, "mlp", 2, 0.62)
    _run(runs, "gru", 1, 0.65)
    shutil.rmtree(runs / "main" / "gru" / "seed_1" / "eval" / "test")
    _run(runs, "lightgbm", 1, 0.64)
    _run(runs, "transformer", 1, 0.70, status="running")  # not completed: ignored
    ensembles = runs / "ensembles"
    folder = ensembles / "ens_x"
    (folder / "eval" / "val").mkdir(parents=True)
    (folder / "eval" / "test").mkdir(parents=True)
    members = [
        {"run": f"main/{m}/seed_{s}", "weight": w, "config_hash": f"h_{m}"}
        for m, s, w in (
            ("mlp", 1, 1 / 6),
            ("mlp", 2, 1 / 6),
            ("gru", 1, 1 / 3),
            ("lightgbm", 1, 1 / 3),
        )
    ]
    meta = {
        "experiment": "main",
        "members": members,
        "n_members": 4,
        "n_params": 4000,
        "train_time_s": 40.0,
    }
    (folder / "meta.json").write_text(json.dumps(meta))
    (folder / "eval" / "val" / "metrics.json").write_text(json.dumps(_metrics(0.55, "val")))
    (folder / "eval" / "test" / "metrics.json").write_text(json.dumps(_metrics(0.58, "test")))
    return {
        "runs": runs,
        "ensembles": ensembles,
        "results": tmp_path / "results",
        "tables": tmp_path / "tables",
    }


def test_runs_are_read_in_ladder_order_and_incomplete_runs_are_skipped(
    roots: dict[str, Path],
) -> None:
    """Completed runs only, ladder order (LightGBM before the networks), flattened metrics."""
    runs = collect_runs("main", roots["runs"])

    assert list(zip(runs["model"], runs["seed"], strict=True)) == [
        ("lightgbm", 1),
        ("mlp", 1),
        ("mlp", 2),
        ("gru", 1),
    ]
    mlp1 = runs.iloc[1]
    assert mlp1["val_ade"] == 0.60 and mlp1["test_ade"] == pytest.approx(0.63)
    assert mlp1["val_ade_7days2"] == pytest.approx(0.61) and mlp1[
        "val_ade_with_traffic"
    ] == pytest.approx(0.58)
    assert mlp1["cpu_batch_1_ms"] == pytest.approx(0.1) and mlp1[
        "mps_per_window_1024_us"
    ] == pytest.approx(2.0)
    assert pd.isna(runs.iloc[3]["test_ade"])  # GRU not evaluated on test


def test_summary_means_stds_medians_and_ensemble_sums(roots: dict[str, Path]) -> None:
    """Mean and std over seeds; median latency; ensemble cost summed over its members."""
    runs = collect_runs("main", roots["runs"])
    ensembles = collect_ensembles("main", roots["runs"], roots["ensembles"])
    summary = summarise(runs, ensembles).set_index("model")

    mlp = summary.loc["mlp"]
    assert mlp["n_runs"] == 2 and mlp["val_ade_mean"] == pytest.approx(0.61)
    assert mlp["val_ade_std"] == pytest.approx(pd.Series([0.60, 0.62]).std(ddof=1))
    assert mlp["cpu_batch_1_ms"] == pytest.approx(0.15)  # median of 0.1 and 0.2
    assert pd.isna(summary.loc["lightgbm", "val_ade_std"])  # one run: no spread
    assert pd.isna(summary.loc["mlp", "val_n_windows_std"])

    ens = summary.loc["ens_x"]
    assert ens["kind"] == "ensemble" and ens["val_ade_mean"] == 0.55 and pd.isna(ens["val_ade_std"])
    assert ens["cpu_batch_1_ms"] == pytest.approx(0.1 + 0.2 + 0.1 + 0.1)
    assert pd.isna(ens["mps_batch_1_ms"])  # LightGBM has no MPS latency
    assert pd.isna(ens["flops_per_sample"])  # LightGBM has no FLOP count
    assert ens["n_params"] == 4000 and ens["train_time_s"] == 40.0


def test_ensemble_labels_describe_members_seeds_and_data() -> None:
    """Labels name the non-network members, the seeds and the wind-free data."""

    def meta(experiment: str, seeds: tuple[int, ...], extra: tuple[str, ...]) -> dict:
        runs = [f"{experiment}/{m}/seed_{s}" for m in ("mlp", "gru", "transformer") for s in seeds]
        runs += [f"{experiment}/{m}/seed_1" for m in extra]
        return {"experiment": experiment, "members": [{"run": r} for r in runs]}

    assert ensemble_label("a", meta("main", (1,), ())) == "Ensemble: networks (seed 1)"
    assert (
        ensemble_label("b", meta("abl_wind", (1, 2, 3), ("lightgbm",)))
        == "Ensemble: networks + LightGBM (3 seeds, no wind)"
    )
    assert (
        ensemble_label("odd", {"experiment": "main", "members": [{"run": "main/knn/seed_1"}]})
        == "odd"
    )


def _check_tabular(text: str) -> None:
    """Every row has as many cells as the column spec, and braces are balanced."""
    n_columns = len(re.search(r"\\begin\{tabular\}\{([lcr]+)\}", text).group(1))
    rows = [
        line for line in text.splitlines() if line.endswith("\\\\") and not line.startswith(" &")
    ]
    assert rows
    for row in rows:
        assert row.count("&") == n_columns - 1, row
    assert text.count("{") == text.count("}")
    assert text.count("\\midrule") >= 2 and text.startswith("% Generated by")


def test_aggregate_writes_csvs_and_well_formed_tables(roots: dict[str, Path]) -> None:
    """Two CSV files and three tables; the best mean of each error column is in bold."""
    written = aggregate(
        "main", roots["runs"], roots["ensembles"], roots["results"], roots["tables"]
    )

    names = sorted(p.name for p in written)
    assert names == [
        "main_cost.tex",
        "main_per_week.tex",
        "main_results.tex",
        "main_runs.csv",
        "main_summary.csv",
    ]
    for path in written:
        if path.suffix == ".tex":
            _check_tabular(path.read_text())
    results = (roots["tables"] / "main_results.tex").read_text()
    assert "\\textbf{0.550}" in results  # the ensemble has the best validation ADE
    assert "0.610 $\\pm$ 0.014" in results  # MLP validation ADE, mean ± std
    assert results.index("LightGBM") < results.index("MLP") < results.index("ens_x")
    assert len(pd.read_csv(roots["results"] / "main_runs.csv")) == 4


def test_cli_aggregate_fails_cleanly_without_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An experiment without completed runs is an error, not an empty table."""
    shutil.copytree(REPO_CONFIG_DIR, tmp_path / "configs")
    monkeypatch.chdir(tmp_path)

    assert cli.main(["aggregate", "--experiment", "main"]) == 1
    assert "no completed run" in capsys.readouterr().err
    assert not (tmp_path / "results").exists()

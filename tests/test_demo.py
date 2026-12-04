"""Tests for the demo data layer, 2D/3D Plotly builders and Plan B HTML export."""

import json
import re
import shutil
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import pytest  # noqa: E402
import yaml  # noqa: E402
from synthetic import write_synthetic_week  # noqa: E402

from demo.core import (  # noqa: E402
    BEST_ENSEMBLE,
    DEFAULT_MODELS,
    HIGHLIGHT_KINDS,
    MODELS,
    TOUR,
    EnsembleRun,
    ablation_gains,
    airborne_points,
    aircraft_telemetry,
    cache_dir_for,
    circuit_window,
    compatible_runs,
    discover_runs,
    ensemble_available,
    grouped_table,
    highlights,
    horizon_table,
    icao,
    list_experiments,
    load_all_points,
    load_ensemble_predictions,
    load_predictions,
    load_windows,
    model_info,
    model_order,
    model_uses_wind,
    one_run_per_model,
    plan_progress,
    results_comparisons,
    results_leaderboard,
    rule_windows,
    runs_table,
    runway_passes,
    scene_catalog,
    scene_data,
    scene_key_of,
    summary_table,
    week_label,
    wind_summary,
    with_wind,
)
from demo.core import test_unlocked as is_test_unlocked  # noqa: E402
from demo.plots import (  # noqa: E402
    accuracy_vs_latency_figure,
    altitude_profile_figure,
    eda_traffic_map_figure,
    grouped_breakdown_figure,
    horizon_comparison_figure,
    scene_animation_2d,
    scene_figure_2d,
    scene_figure_3d,
    traffic_figure,
    training_curves_figure,
    window_horizon_figure,
)
from demo.prepare import export_plan_b_html, prepare_all  # noqa: E402
from trajair_forecasting import cli  # noqa: E402
from trajair_forecasting.config import load_data_config  # noqa: E402
from trajair_forecasting.data import splits  # noqa: E402

REPO_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture
def demo_workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create an isolated working directory with synthetic data and one completed run.

    Args:
        tmp_path: Pytest temporary folder.
        monkeypatch: Pytest fixture for cwd and validation tolerance.

    Returns:
        Path to the temporary workspace.
    """
    shutil.copytree(REPO_CONFIG_DIR, tmp_path / "configs")
    data_yaml = tmp_path / "configs" / "data.yaml"
    content = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    content.update(weeks=["7days1"], val_fraction=0.2)
    data_yaml.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    main_yaml = tmp_path / "configs" / "experiments" / "main.yaml"
    main_yaml.write_text(
        re.sub(
            r"^test_unlocked: (true|false)",
            "test_unlocked: false",
            main_yaml.read_text(),
            flags=re.M,
        ),
        encoding="utf-8",
    )
    write_synthetic_week(tmp_path / "data")
    monkeypatch.setattr(splits, "VAL_SHARE_TOLERANCE", 1.0)
    monkeypatch.chdir(tmp_path)
    assert cli.main(["train", "--experiment", "main", "--models", "constant_velocity"]) == 0
    return tmp_path


def test_model_helpers_and_wind_summaries() -> None:
    """Model metadata ordering, ICAO formatting, and wind interpretation work."""
    assert model_order("constant_velocity") < model_order("ridge") < model_order("transformer")
    assert model_order("unknown_model") >= len(["constant_velocity"])
    assert model_info("unknown_model").family == "other"
    assert icao(10620674) == "A20F02"

    pos_wind = wind_summary(3.0, 1.0)
    assert pos_wind["landing"] == "-x" and pos_wind["pattern_side"] == "y<0"
    neg_wind = wind_summary(-3.0, 0.0)
    assert neg_wind["landing"] == "+x" and neg_wind["pattern_side"] == "y>0"
    calm = wind_summary(0.2, 0.1)
    assert calm["landing"] is None and calm["pattern_side"] is None

    # Weeks are labelled with their real periods (report Table 1).
    assert week_label("7days1") == "Week 1 (Sep 2020)"
    assert week_label("7days2") == "Week 2 (Mar 2021)"
    # The default models exist, and every model has its own colour and marker/dash pair.
    assert set(DEFAULT_MODELS) <= set(MODELS) and BEST_ENSEMBLE in MODELS
    colors = [info.color for info in MODELS.values()]
    assert len(set(colors)) == len(colors)

    X = np.zeros((2, 11, 8), dtype=np.float32)
    mod = with_wind(X, ["dx", "dy", "dz", "x", "y", "z", "wind_x", "wind_y"], 4.5, -2.0)
    np.testing.assert_allclose(mod[..., 6], 4.5)
    np.testing.assert_allclose(mod[..., 7], -2.0)
    assert np.all(X == 0.0)


def test_core_tables_scenes_and_predictions(demo_workdir: Path) -> None:
    """Core run discovery, tables, scenes, telemetry, and prediction caching work end-to-end."""
    runs_root = demo_workdir / "runs"
    data_root = demo_workdir / "data"
    cache_root = data_root / "cache"
    cfg_dir = demo_workdir / "configs"
    demo_root = data_root / "demo"

    assert list_experiments(runs_root) == ["main"]
    assert not is_test_unlocked("main", cfg_dir)
    runs = discover_runs("main", runs_root)
    assert len(runs) == 1
    assert not model_uses_wind(runs[0])

    data_cfg = load_data_config(cfg_dir)
    cache_dir = cache_dir_for(data_cfg, data_root, cache_root)
    compat, incompat = compatible_runs(runs, cache_dir)
    assert len(compat) == 1 and not incompat
    chosen = one_run_per_model(compat, seed=1)
    assert list(chosen) == ["constant_velocity"]

    tbl = runs_table(runs, "val")
    summary = summary_table(tbl)
    hdf = horizon_table(runs, "val")
    gdf = grouped_table(runs, "val", "by_traffic")
    assert len(summary) == 1
    assert len(hdf) == 12
    assert not gdf.empty

    windows = load_windows(cache_dir, "val")
    points = load_all_points(data_root, data_cfg.weeks)
    cat = scene_catalog(windows.meta, points)
    assert not cat.empty

    # Prediction loading from run parquet, then computed demo cache
    pos_run, src = load_predictions(runs[0], "val", windows, cache_dir, demo_root=demo_root)
    assert src == "run" and pos_run is not None and pos_run.shape == windows.P_true.shape

    (runs[0].run_dir / "predictions" / "val.parquet").unlink()
    pos_comp, src2 = load_predictions(runs[0], "val", windows, cache_dir, demo_root=demo_root)
    assert src2 == "computed" and pos_comp is not None
    pos_cached, src3 = load_predictions(runs[0], "val", windows, cache_dir, demo_root=demo_root)
    assert src3 == "demo" and pos_cached is not None
    np.testing.assert_allclose(pos_run, pos_cached, atol=1e-5)

    # Classical runs without git-ignored model.joblib refit automatically in memory
    assert cli.main(["train", "--experiment", "main", "--models", "ridge"]) == 0
    ridge_run = next(r for r in discover_runs("main", runs_root) if r.model == "ridge")
    (ridge_run.run_dir / "model.joblib").unlink()
    (ridge_run.run_dir / "predictions" / "val.parquet").unlink()
    ridge_pos, ridge_src = load_predictions(
        ridge_run, "val", windows, cache_dir, demo_root=demo_root
    )
    assert ridge_src == "computed" and ridge_pos is not None
    assert ridge_pos.shape == windows.P_true.shape
    assert not (ridge_run.run_dir / "model.joblib").exists()

    # Scene replay data, telemetry, and highlights
    first_wid = str(windows.meta["window_id"].iloc[0])
    skey, aid, t = scene_key_of(first_wid)
    sdata = scene_data(windows, points, skey)
    telem = aircraft_telemetry(sdata, windows, aid, t)
    assert telem["present"] and telem["window_row"] is not None
    hi = highlights(windows.meta, {"constant_velocity": np.zeros(len(windows))})
    assert "physics_fails" in hi

    # The report's rule picks the same kinds of key moments on any split.
    chosen = rule_windows(windows, pos_run)
    assert set(chosen) <= {"straight", "turning", "climbing", "descending", "all_fail"}
    circuit = circuit_window(windows, points, pos_run, pos_run)
    assert circuit is None or circuit in set(windows.meta["window_id"])
    if chosen:
        assert "all_fail" in chosen
        assert set(chosen.values()) <= set(windows.meta["window_id"])
        assert "all_fail" not in rule_windows(windows, None)


def test_training_circuits_and_tour() -> None:
    """Runway passes count laps of the pattern; every tour step opens a known key moment."""
    lap = np.array([[-1.0, 1.4, 0.7], [0.5, 0.0, 0.4], [2.0, 0.0, 0.5], [3.0, -1.4, 0.7]])
    two_laps = np.vstack([lap, lap])
    assert runway_passes(lap) == 1
    assert runway_passes(two_laps) == 2
    assert runway_passes(np.empty((0, 3))) == 0
    assert [step.kind for step in TOUR] == [
        "turning",
        "climbing",
        "circuits",
        "straight",
        "all_fail",
    ]
    assert {step.kind for step in TOUR} <= set(HIGHLIGHT_KINDS)


def test_ensemble_predictions_are_read_not_recomputed(demo_workdir: Path) -> None:
    """A saved ensemble is shown like a model, and its metrics feed the horizon table."""
    runs_root = demo_workdir / "runs"
    data_root = demo_workdir / "data"
    cfg_dir = demo_workdir / "configs"
    ens_root = runs_root / "ensembles"
    run = discover_runs("main", runs_root)[0]
    data_cfg = load_data_config(cfg_dir)
    windows = load_windows(cache_dir_for(data_cfg, data_root, data_root / "cache"), "val")

    folder = ens_root / BEST_ENSEMBLE
    assert not ensemble_available(BEST_ENSEMBLE, "main", "val", ens_root)
    (folder / "predictions").mkdir(parents=True)
    (folder / "eval" / "val").mkdir(parents=True)
    shutil.copy(run.run_dir / "predictions" / "val.parquet", folder / "predictions" / "val.parquet")
    shutil.copy(
        run.run_dir / "eval" / "val" / "metrics.json", folder / "eval" / "val" / "metrics.json"
    )
    (folder / "meta.json").write_text(json.dumps({"experiment": "main"}), encoding="utf-8")

    assert ensemble_available(BEST_ENSEMBLE, "main", "val", ens_root)
    assert not ensemble_available(BEST_ENSEMBLE, "abl_wind", "val", ens_root)
    assert not ensemble_available(BEST_ENSEMBLE, "main", "test", ens_root)
    positions, source = load_ensemble_predictions(BEST_ENSEMBLE, "val", windows, ens_root)
    expected, _ = load_predictions(run, "val", windows, demo_workdir / "unused")
    assert source == "ensemble"
    np.testing.assert_allclose(positions, expected)
    missing, reason = load_ensemble_predictions(BEST_ENSEMBLE, "test", windows, ens_root)
    assert missing is None and "trajair ensemble" in reason

    hdf = horizon_table([run, EnsembleRun(BEST_ENSEMBLE, ens_root)], "val")
    assert set(hdf["model"]) == {"constant_velocity", BEST_ENSEMBLE} and len(hdf) == 24


def test_results_tables_match_the_generated_csv() -> None:
    """The results tab reads the report's generated tables (ensembles, intervals, ablations)."""
    board = results_leaderboard("val")
    if board.empty:
        pytest.skip("results/main_summary.csv not generated")
    summary = pd.read_csv(_REPO_ROOT / "results" / "main_summary.csv")
    row = board.set_index("model").loc["mlp"]
    expected = summary.set_index("model").loc["mlp"]
    assert row["ade"] == pytest.approx(expected["val_ade_mean"])
    assert row["ade_low"] <= row["ade"] <= row["ade_high"]
    assert BEST_ENSEMBLE in set(board["model"])
    assert set(board["kind"]) == {"model", "ensemble"}

    comparisons = results_comparisons("val")
    assert not comparisons.empty and "split" not in comparisons
    gains = ablation_gains()
    assert {"variant", "model", "gain_km", "gain_low", "gain_high"} <= set(gains.columns)

    assert len(accuracy_vs_latency_figure(board).data) == len(board.dropna(subset=["cpu_ms"]))
    assert len(traffic_figure(board).data) == 2


def test_plots_and_plan_b_export(demo_workdir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """All 2D/3D Plotly figures and offline Plan B HTML export build cleanly."""
    import demo.core as core_mod

    runs_root = demo_workdir / "runs"
    data_root = demo_workdir / "data"
    cfg_dir = demo_workdir / "configs"
    demo_root = data_root / "demo"

    monkeypatch.setattr(core_mod, "DATA_ROOT", data_root)
    monkeypatch.setattr(core_mod, "CACHE_ROOT", data_root / "cache")
    monkeypatch.setattr(core_mod, "DEMO_ROOT", demo_root)
    monkeypatch.setattr(core_mod, "RUNS_ROOT", runs_root)
    monkeypatch.setattr(core_mod, "CONFIG_DIR", cfg_dir)

    data_cfg = load_data_config(cfg_dir)
    cache_dir = cache_dir_for(data_cfg, data_root, data_root / "cache")
    windows = load_windows(cache_dir, "val")
    points = load_all_points(data_root, data_cfg.weeks)
    runs = discover_runs("main", runs_root)
    pos, _ = load_predictions(runs[0], "val", windows, cache_dir, demo_root=demo_root)
    assert pos is not None
    preds = {"constant_velocity": pos}

    first_wid = str(windows.meta["window_id"].iloc[0])
    skey, aid, t = scene_key_of(first_wid)
    sdata = scene_data(windows, points, skey)
    row_idx = int(sdata.lookup[(aid, t)])

    fig2d = scene_figure_2d(sdata, windows, aid, t, preds)
    fig3d = scene_figure_3d(sdata, windows, aid, t, preds)
    anim = scene_animation_2d(sdata, windows, aid, preds, step_s=20)
    alt = altitude_profile_figure(sdata, windows, aid, t, preds)
    wh = window_horizon_figure(windows.P_true[row_idx], {"constant_velocity": pos[row_idx]})

    for fig in (fig2d, fig3d, anim, alt, wh):
        assert isinstance(fig, go.Figure) and len(fig.data) > 0

    names_2d = {tr.name for tr in fig2d.data}
    names_3d = {tr.name for tr in fig3d.data if tr.showlegend is not False}
    names_anim = {tr.name for tr in anim.data if tr.showlegend is not False}
    assert "Runway: 1.46 km" in names_2d
    assert f"Our Plane: {icao(aid)}" in names_2d
    assert not any("Observed" in str(n) for n in names_2d)
    assert len(fig2d.layout.annotations) == len(fig3d.layout.annotations)
    assert len(fig2d.layout.annotations) == len(anim.layout.annotations)
    ranks_2d = {tr.name: tr.legendrank for tr in fig2d.data if tr.showlegend is not False}
    ranks_3d = {tr.name: tr.legendrank for tr in fig3d.data if tr.showlegend is not False}
    assert all(ranks_2d[k] == ranks_3d[k] for k in ranks_2d.keys() & ranks_3d.keys())
    assert {"Runway: 1.46 km", "Past track", "True future (120 s)"} <= names_3d
    assert {"Runway: 1.46 km", "Past track", "True future (120 s)"} <= names_anim

    assert len(anim.frames) >= 2
    expected_dyn_len = len(anim.frames[0].data)
    assert all(len(fr.data) == expected_dyn_len for fr in anim.frames)
    # Frame 0 always includes non-empty True future (120 s) so its legend shows immediately
    true_f0 = next(tr for tr in anim.frames[0].data if tr.name == "True future (120 s)")
    assert len(true_f0.x) > 0

    # Runway-centered bounds stay invariant across timestamps in both 2D and 3D
    alt_t = int(sdata.window_times(aid)[-1])
    fig2d_later = scene_figure_2d(sdata, windows, aid, alt_t, preds)
    fig3d_later = scene_figure_3d(sdata, windows, aid, alt_t, preds)
    assert list(fig2d.layout.xaxis.range) == list(fig2d_later.layout.xaxis.range)
    assert list(fig2d.layout.yaxis.range) == list(fig2d_later.layout.yaxis.range)
    assert list(fig3d.layout.scene.xaxis.range) == list(fig3d_later.layout.scene.xaxis.range)
    assert list(fig3d.layout.scene.yaxis.range) == list(fig3d_later.layout.scene.yaxis.range)
    from demo.core import RUNWAY

    xr = fig2d.layout.xaxis.range
    yr = fig2d.layout.yaxis.range
    assert np.isclose(0.5 * (xr[0] + xr[1]), float(RUNWAY[:, 0].mean()))
    assert np.isclose(0.5 * (yr[0] + yr[1]), float(RUNWAY[:, 1].mean()))

    summary = summary_table(runs_table(runs, "val"))
    hdf = horizon_table(runs, "val")
    gdf = grouped_table(runs, "val", "by_week")
    assert isinstance(horizon_comparison_figure(hdf), go.Figure)
    assert isinstance(horizon_comparison_figure(hdf, relative_to_physics=True), go.Figure)
    assert len(summary) == 1
    assert isinstance(grouped_breakdown_figure(gdf), go.Figure)

    fake_hist = pd.DataFrame(
        {"model": ["mlp", "mlp"], "seed": [1, 1], "epoch": [1, 2], "val_ade": [1.0, 0.7]}
    )
    assert len(training_curves_figure(fake_hist).data) == 1

    eda_pts = airborne_points(points, max_points=500)
    assert len(eda_traffic_map_figure(eda_pts, view_3d=False).data) == 2
    assert len(eda_traffic_map_figure(eda_pts, view_3d=True).data) == 2

    html_out = export_plan_b_html(
        "main",
        "val",
        scene_key=skey,
        aircraft_id=aid,
        step_s=20,
        runs_root=runs_root,
        data_root=data_root,
        demo_root=demo_root,
        config_dir=cfg_dir,
    )
    assert html_out.is_file() and html_out.stat().st_size > 100_000
    assert "plotly" in html_out.read_text(encoding="utf-8").lower()

    prep = prepare_all(
        "main",
        "val",
        export_html=False,
        runs_root=runs_root,
        data_root=data_root,
        demo_root=demo_root,
        config_dir=cfg_dir,
    )
    assert "constant_velocity/seed_1" in prep


def test_plan_progress_reads_real_execution_plan() -> None:
    """Execution plan parser extracts phases and step statuses."""
    df = plan_progress()
    assert not df.empty
    assert {"phase", "step", "title", "status"}.issubset(df.columns)

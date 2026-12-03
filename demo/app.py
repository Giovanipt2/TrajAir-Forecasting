"""Interactive 2D/3D Streamlit demo for TrajAir trajectory forecasting (Phase 5).

Launch offline from the repository root::

    uv run streamlit run demo/app.py
"""

import html
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from demo.core import (  # noqa: E402
    ABLATIONS_FIGURE,
    BEST_ENSEMBLE,
    DATA_ROOT,
    DEFAULT_MODELS,
    EDA_FIGURES,
    LITERATURE_BENCHMARKS,
    RUNS_ROOT,
    TOUR,
    EnsembleRun,
    ablation_gains,
    airborne_points,
    aircraft_telemetry,
    cache_dir_for,
    cache_summary,
    circuit_window,
    compatible_runs,
    default_data_config,
    discover_runs,
    ensemble_available,
    figure_windows,
    grouped_table,
    highlights,
    history_table,
    horizon_table,
    icao,
    list_experiments,
    load_all_points,
    load_ensemble_predictions,
    load_model,
    load_predictions,
    load_windows,
    model_info,
    model_uses_wind,
    one_run_per_model,
    plan_progress,
    results_comparisons,
    results_leaderboard,
    rule_windows,
    scene_catalog,
    scene_data,
    scene_key_of,
    test_unlocked,
    week_label,
    wind_summary,
    window_errors,
    with_wind,
)
from demo.plots import (  # noqa: E402
    accuracy_vs_latency_figure,
    altitude_profile_figure,
    eda_traffic_map_figure,
    grouped_breakdown_figure,
    horizon_comparison_figure,
    scene_animation_2d,
    scene_figure_3d,
    traffic_figure,
    training_curves_figure,
    window_horizon_figure,
)
from trajair_forecasting.data.windows import WindowSet  # noqa: E402

# Hide Plotly's floating toolbar across every chart.
PLOTLY_CONFIG: dict[str, bool] = {"displayModeBar": False}

_PLOTLY_FRAME_SYNC = st.components.v2.component(
    "trajair_plotly_frame_sync",
    html="",
    css="",
    js="""
    export default function(component) {
        const { setTriggerValue } = component;
        let attached = null;
        let lastSent = null;
        let lastTs = 0;
        let timer = null;

        const emit = (tStr, waitMs) => {
            const val = parseInt(tStr, 10);
            if (Number.isNaN(val) || val === lastSent) return;
            clearTimeout(timer);
            const now = Date.now();
            if (waitMs === 0 || now - lastTs >= 250) {
                lastTs = now;
                lastSent = val;
                setTriggerValue("t", val);
            } else {
                timer = setTimeout(() => {
                    lastTs = Date.now();
                    lastSent = val;
                    setTriggerValue("t", val);
                }, waitMs);
            }
        };

        const activeLabel = (gd) => {
            try {
                const sl = gd._fullLayout.sliders[0];
                if (sl && sl.steps && sl.steps[sl.active]) return sl.steps[sl.active].label;
            } catch (_) {}
            return null;
        };

        const attach = () => {
            const plots = document.querySelectorAll(".js-plotly-plot");
            for (const gd of plots) {
                const sliders = gd && gd._fullLayout && gd._fullLayout.sliders;
                if (gd && sliders && sliders.length > 0 && typeof gd.on === "function") {
                    if (attached === gd) return;
                    attached = gd;
                    gd.on("plotly_sliderchange", (ev) => {
                        if (ev && ev.step && ev.step.label) emit(ev.step.label, 60);
                    });
                    gd.on("plotly_animatingframe", (ev) => {
                        if (ev && ev.name) emit(ev.name, 220);
                    });
                    gd.on("plotly_animated", () => {
                        const lbl = activeLabel(gd);
                        if (lbl) emit(lbl, 0);
                    });
                    return;
                }
            }
        };

        attach();
        const poll = setInterval(attach, 250);
        return () => {
            clearTimeout(timer);
            clearInterval(poll);
        };
    }
    """,
    isolate_styles=False,
)

_HIGHLIGHT_LABELS: dict[str, str] = {
    "turning": "Turning",
    "straight": "Straight",
    "climbing": "Climbing",
    "descending": "Descending",
    "circuits": "Circuits",
    "learning_wins": "AI Wins",
    "physics_wins": "Physics Wins",
    "disagree": "Disagree",
    "all_fail": "Hard Case",
    "all_good": "Easy Case",
    "physics_fails": "Physics Fails",
}

_BASE_CSS = """
<style>
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {display: none;}
    header[data-testid="stHeader"] {
        background: #ffffff;
        border-bottom: 1px solid #e6e9ef;
        height: 3.0rem;
    }
    .trajair-topbar {
        position: fixed;
        top: 0.42rem;
        left: 1.4rem;
        z-index: 999995;
        display: flex;
        align-items: center;
        gap: 0.45rem;
        max-width: calc(100vw - 240px);
        overflow: hidden;
        white-space: nowrap;
        pointer-events: none;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    .trajair-topbar .tb-title {
        font-size: 1.02rem;
        font-weight: 700;
        color: #111827;
        margin-right: 0.25rem;
    }
    .trajair-topbar .tb-pill {
        font-size: 0.76rem;
        font-weight: 600;
        color: #334155;
        background: #f1f5f9;
        border: 1px solid #e2e8f0;
        border-radius: 999px;
        padding: 0.12rem 0.55rem;
    }
    .block-container {
        padding-top: 3.1rem !important;
        padding-bottom: 0.4rem !important;
        padding-left: 1.4rem !important;
        padding-right: 1.4rem !important;
        max-width: 100% !important;
    }
    div[data-testid="stVerticalBlock"] > div {gap: 0.35rem;}
    div[data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.10);
        border: 1px solid rgba(128, 128, 128, 0.35);
        border-radius: 6px;
        padding: 0.30rem 0.50rem;
    }
    div[data-testid="stMetricLabel"] p {font-size: 0.70rem !important;}
    div[data-testid="stMetricValue"] {font-size: 1.02rem !important;}
    div[data-testid="stMetricDelta"] {font-size: 0.68rem !important;}
</style>
"""


# --------------------------------------------------------------------------- cached loaders


@st.cache_data(show_spinner="Loading TrajAir flight tracks...")
def _cached_points(weeks: tuple[str, ...]) -> pd.DataFrame:
    """Load and cache all scene points once per session."""
    return load_all_points(DATA_ROOT, list(weeks))


@st.cache_data(show_spinner="Loading cached windows...")
def _cached_windows(cache_dir_str: str, split: str) -> WindowSet:
    """Load and cache split window arrays and metadata."""
    return load_windows(Path(cache_dir_str), split)


@st.cache_data(show_spinner=False)
def _cached_scene_data(
    cache_dir_str: str,
    split: str,
    scene_key: tuple[str, str, int],
    weeks: tuple[str, ...],
):
    """Build and cache a scene's tracks and window lookup table."""
    return scene_data(_cached_windows(cache_dir_str, split), _cached_points(weeks), scene_key)


@st.cache_data(show_spinner="Indexing airport scenes...")
def _cached_catalog(cache_dir_str: str, split: str, weeks: tuple[str, ...]) -> pd.DataFrame:
    """Build and cache the scene catalog table."""
    windows = _cached_windows(cache_dir_str, split)
    points = _cached_points(weeks)
    return scene_catalog(windows.meta, points)


@st.cache_data(show_spinner="Sampling EDA traffic map...")
def _cached_eda_points(weeks: tuple[str, ...]) -> pd.DataFrame:
    """Compute airborne training points with speed for the EDA explorer."""
    return airborne_points(_cached_points(weeks))


@st.cache_resource
def _cached_model(run_dir_str: str, cache_dir_str: str):
    """Load and cache a fitted model on CPU for live What-If wind inference."""
    from demo.core import read_run

    run = read_run(Path(run_dir_str))
    return load_model(run, Path(cache_dir_str), device="cpu")


def _get_predictions(
    chosen_runs: dict[str, object],
    selected_models: list[str],
    split: str,
    windows: WindowSet,
    cache_dir: Path,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Load or compute predictions for selected runs, cached in session_state."""
    pred_key = "pred_cache"
    cache_map: dict[tuple[str, str, int, str], tuple[np.ndarray, str]] = (
        st.session_state.setdefault(pred_key, {})
    )
    preds: dict[str, np.ndarray] = {}
    issues: dict[str, str] = {}
    for mname in selected_models:
        if mname == BEST_ENSEMBLE:
            key = ("ensemble", mname, 0, split)
            if key not in cache_map:
                pos, src = load_ensemble_predictions(mname, split, windows)
                if pos is None:
                    issues[mname] = src
                    continue
                cache_map[key] = (pos, src)
            preds[mname], _ = cache_map[key]
            continue
        run = chosen_runs.get(mname)
        if run is None:
            continue
        key = (run.experiment, run.model, run.seed, split)
        if key in cache_map:
            preds[mname], _ = cache_map[key]
            continue
        bar = st.progress(0.0, text=f"Computing {model_info(mname).label} predictions...")
        pos, src = load_predictions(
            run,
            split,
            windows,
            cache_dir,
            compute=True,
            progress=lambda frac, b=bar: b.progress(frac),
        )
        bar.empty()
        if pos is not None:
            cache_map[key] = (pos, src)
            preds[mname] = pos
        else:
            issues[mname] = src
    return preds, issues


# --------------------------------------------------------------------------- UI helpers


def _chart(fig, key: str | None = None) -> None:
    """Render a Plotly figure without Streamlit theme overrides or floating toolbar."""
    st.plotly_chart(fig, width="stretch", theme=None, config=PLOTLY_CONFIG, key=key)


def _jump_to_window(window_id: str, catalog: pd.DataFrame, split: str) -> None:
    """Update session state to point the replay tab to ``window_id``."""
    skey, aid, t = scene_key_of(window_id)
    week, src, scene_num = skey
    matches = catalog[
        (catalog["week"] == week)
        & (catalog["source_split"] == src)
        & (catalog["scene"] == scene_num)
    ]
    if matches.empty:
        return
    st.session_state[f"scene_{split}"] = skey
    st.session_state[f"aircraft_{split}"] = aid
    st.session_state[f"frame_{split}"] = t
    st.session_state[f"slider_{split}_{skey}_{aid}"] = t


_HIGHLIGHT_HELP: dict[str, str] = {
    "turning": "The report's turning flight (largest heading change, by rule).",
    "straight": "The report's straight flight (smallest heading change, level).",
    "climbing": "The report's climbing flight.",
    "descending": "The report's descending flight.",
    "circuits": "The aircraft flying the most training circuits (touch-and-go).",
    "learning_wins": "Where the best learned model beats physics by the most.",
    "physics_wins": "Where physics beats every learned model by the most.",
    "disagree": "Where the models shown disagree the most.",
    "all_fail": "A window where every model shown is far off.",
    "all_good": "A window where every model shown is close.",
    "physics_fails": "Physics' largest error.",
}


def _on_tour_change(hi: dict[str, str], catalog: pd.DataFrame, split: str) -> None:
    """Open the flight of the selected tour step, in the 2D view (radio callback)."""
    kind = st.session_state.get("tour_step")
    if kind in hi:
        _jump_to_window(hi[kind], catalog, split)
        st.session_state["view_mode"] = "2D"
        st.session_state["jump_seq"] = st.session_state.get("jump_seq", 0) + 1


def _fmt_mean_std(row: pd.Series, col: str, seeds: int) -> str:
    """Format mean or mean ± std for leaderboard display."""
    mean_val = row.get(f"{col}_mean")
    if pd.isna(mean_val):
        return "—"
    if seeds == 1:
        return f"{mean_val:.3f}"
    std_val = row.get(f"{col}_std", 0.0)
    return f"{mean_val:.3f} ± {std_val:.3f}"


def _render_topbar(
    experiment: str,
    split: str,
    unlocked: bool,
    selected_models: list[str],
) -> None:
    """Inject the compact project title & status badges into Streamlit's top white Deploy bar."""
    split_txt = f"{split.upper()}" + (" (test unlocked)" if unlocked else " (test locked)")
    models_txt = ", ".join(model_info(m).label for m in selected_models) or "No model"
    pills = [experiment, split_txt, models_txt]
    pills_html = "".join(f'<span class="tb-pill">{html.escape(p)}</span>' for p in pills)
    st.markdown(
        _BASE_CSS + f'<div class="trajair-topbar">'
        f'<span class="tb-title">✈️ TrajAir — 2D/3D Trajectory Forecasting</span>'
        f"{pills_html}</div>",
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- Tab 1: Simulation


def _cached_ade_and_highlights(
    experiment: str,
    split: str,
    cache_dir: Path,
    windows: WindowSet,
    predictions: dict[str, np.ndarray],
    points: pd.DataFrame,
    chosen_runs: dict[str, object],
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Cache split-wide per-window ADE arrays and curated highlights across frames.

    On the test split, the rule-based flights of the report and the training-circuit flight
    of the guided tour are added (they do not depend on the models shown).
    """
    key = (experiment, split, tuple(sorted(predictions)))
    cached = st.session_state.get("ade_hi_cache")
    if cached and cached.get("key") == key:
        return cached["ade"], cached["hi"]
    per_window_ade = {
        mname: window_errors(pos, windows.P_true).mean(axis=-1)
        for mname, pos in predictions.items()
    }
    if split == "val":
        fixed = figure_windows(cache_dir)
    else:
        ensemble = predictions.get(BEST_ENSEMBLE)
        if ensemble is None:
            ensemble, _ = load_ensemble_predictions(BEST_ENSEMBLE, split, windows)
        fixed = rule_windows(windows, ensemble)
        physics_run = chosen_runs.get("constant_velocity")
        physics = predictions.get("constant_velocity")
        if physics is None and physics_run is not None:
            physics, _ = load_predictions(physics_run, split, windows, cache_dir)
        if ensemble is not None and physics is not None:
            circuits = circuit_window(windows, points, physics, ensemble)
            if circuits is not None:
                fixed["circuits"] = circuits
    hi = highlights(windows.meta, per_window_ade, fixed=fixed)
    st.session_state["ade_hi_cache"] = {"key": key, "ade": per_window_ade, "hi": hi}
    return per_window_ade, hi


@st.fragment
def _render_right_panel(
    sdata,
    windows: WindowSet,
    chosen_aircraft: int,
    f_state: str,
    t_min: int,
    t_max: int,
    predictions: dict[str, np.ndarray],
    data_cfg,
    whatif_preds_all: dict[str, np.ndarray] | None,
    sync_from_2d: bool,
) -> None:
    """Render live telemetry, window errors and profile charts independently of 2D Map."""
    if sync_from_2d:
        sync_res = _PLOTLY_FRAME_SYNC(
            key=f"sync_{sdata.key}_{chosen_aircraft}", on_t_change=lambda: None
        )
        if getattr(sync_res, "t", None) is not None:
            st.session_state[f_state] = int(np.clip(int(sync_res.t), t_min, t_max))

    t_cur = int(np.clip(st.session_state[f_state], t_min, t_max))
    telem = aircraft_telemetry(sdata, windows, chosen_aircraft, t_cur)
    if telem.get("present"):
        m1, m2, m3, m4 = st.columns(4)
        neutral = {"delta_color": "off", "delta_arrow": "off"}
        m1.metric(
            "Speed", f"{telem['speed_mps']:.0f} m/s", f"{telem['speed_kt']:.0f} kt", **neutral
        )
        m2.metric("Altitude", f"{telem['z_km']:.2f} km", f"{telem['z_ft']:.0f} ft", **neutral)
        m3.metric(
            "Climb", f"{telem['climb_mps']:+.1f} m/s", f"{telem['climb_fpm']:+.0f} fpm", **neutral
        )
        ws = wind_summary(telem["wind_x"], telem["wind_y"])
        m4.metric("Wind", f"{ws['speed_mps']:.1f} m/s", f"x={telem['wind_x']:+.1f}", **neutral)

        traffic_txt = (
            f"With traffic ({telem['nearest_km']:.2f} km, {telem['n_other']} other)"
            if telem["with_traffic"]
            else f"Alone ({telem['n_other']} other in scene)"
        )
        st.caption(f"Traffic: {traffic_txt}")

    row_idx = telem.get("window_row")
    whatif_row = (
        {m: (arr[int(row_idx)] if arr.ndim == 3 else arr) for m, arr in whatif_preds_all.items()}
        if whatif_preds_all and row_idx is not None
        else None
    )
    if row_idx is not None and predictions:
        truth = windows.P_true[int(row_idx)]
        err_rows = []
        win_preds = {}
        for mname, arr in predictions.items():
            p = arr[int(row_idx)]
            win_preds[mname] = p
            dists = np.linalg.norm(p - truth, axis=-1)
            err_rows.append(
                {
                    "Model": model_info(mname).label,
                    "ADE": int(round(float(dists.mean() * 1000.0))),
                    "FDE": int(round(float(dists[-1] * 1000.0))),
                    "|dz|": int(round(float(np.abs(p[:, 2] - truth[:, 2]).mean() * 1000.0))),
                }
            )
        st.caption(f"Errors at t = {t_cur} s (m)")
        st.dataframe(
            pd.DataFrame(err_rows),
            hide_index=True,
            width="stretch",
            height=min(215, 38 + 35 * len(err_rows)),
        )
    else:
        st.info("No prediction window at this frame (segment end < 120s or ground).")

    alt_fig = altitude_profile_figure(
        sdata,
        windows,
        chosen_aircraft,
        t_cur,
        predictions,
        obs_len=data_cfg.obs_len,
        pred_step=data_cfg.pred_step,
        whatif_predictions=whatif_row,
        height=180,
        show_legend=False,
    )
    _chart(alt_fig, key=f"alt_prof_{sdata.key}_{chosen_aircraft}")

    if row_idx is not None and predictions:
        truth = windows.P_true[int(row_idx)]
        win_preds = {m: arr[int(row_idx)] for m, arr in predictions.items()}
        wh_fig = window_horizon_figure(
            truth, win_preds, pred_step=data_cfg.pred_step, height=175, show_legend=False
        )
        _chart(wh_fig, key=f"wh_err_{sdata.key}_{chosen_aircraft}")


@st.fragment
def _render_simulation_tab(
    experiment: str,
    experiments: list[str],
    split: str,
    cache_dir: Path,
    windows: WindowSet,
    points: pd.DataFrame,
    chosen_runs: dict[str, object],
    available_models: list[str],
    selected_models: list[str],
    data_cfg,
) -> None:
    """Render the zero-scroll 3-column cockpit around the runway-centred 2D/3D simulation."""
    catalog = _cached_catalog(str(cache_dir), split, tuple(data_cfg.weeks))
    if catalog.empty:
        st.warning("No scenes found in this split.")
        return

    predictions, issues = _get_predictions(chosen_runs, selected_models, split, windows, cache_dir)
    for mname, reason in issues.items():
        st.warning(f"{model_info(mname).label}: predictions unavailable ({reason})")

    _, hi = _cached_ade_and_highlights(
        experiment, split, cache_dir, windows, predictions, points, chosen_runs
    )
    tour = [step for step in TOUR if step.kind in hi] if split == "test" else []
    if tour and "tour_step" not in st.session_state:
        st.session_state["tour_step"] = tour[0].kind
        _jump_to_window(hi[tour[0].kind], catalog, split)

    left_col, center_col, right_col = st.columns([1.10, 2.40, 1.45], gap="medium")

    # ---------------------------------------- LEFT: Simple Controls & Moments
    with left_col:
        if tour:
            st.radio(
                "Guided tour",
                [step.kind for step in tour],
                key="tour_step",
                format_func=lambda kind: next(t.title for t in tour if t.kind == kind),
                on_change=_on_tour_change,
                args=(hi, catalog, split),
                help="Five test flights to present in about five minutes.",
            )
        ordered_cat = catalog.sort_values(
            ["max_simultaneous", "n_predicted", "n_windows"], ascending=False
        )
        scene_keys = [
            (str(r["week"]), str(r["source_split"]), int(r["scene"]))
            for _, r in ordered_cat.iterrows()
        ]
        scene_labels = {
            (str(r["week"]), str(r["source_split"]), int(r["scene"])): (
                f"{' '.join(week_label(str(r['week'])).split(' ')[:2])} "
                f"· sc {int(r['scene'])} ({int(r['n_aircraft'])} ac, {int(r['duration_s'])}s)"
            )
            for _, r in ordered_cat.iterrows()
        }

        skey_state = f"scene_{split}"
        if st.session_state.get(skey_state) not in scene_labels:
            st.session_state[skey_state] = scene_keys[0]
        chosen_scene = st.selectbox(
            "Scene",
            scene_keys,
            index=scene_keys.index(st.session_state[skey_state]),
            format_func=lambda k: scene_labels[k],
        )
        st.session_state[skey_state] = chosen_scene

        sdata = _cached_scene_data(str(cache_dir), split, chosen_scene, tuple(data_cfg.weeks))
        pred_aircraft = [aid for aid in sdata.tracks if len(sdata.window_times(aid)) > 0]
        if not pred_aircraft:
            pred_aircraft = list(sdata.tracks)
        pred_aircraft.sort(key=lambda aid: len(sdata.window_times(aid)), reverse=True)

        aid_state = f"aircraft_{split}"
        if st.session_state.get(aid_state) not in pred_aircraft:
            st.session_state[aid_state] = pred_aircraft[0]
        chosen_aircraft = st.selectbox(
            "Our Plane (ICAO)",
            pred_aircraft,
            index=pred_aircraft.index(st.session_state[aid_state]),
            format_func=lambda a: f"{icao(a)} ({len(sdata.window_times(a))} win)",
        )
        st.session_state[aid_state] = chosen_aircraft

        st.session_state.setdefault("view_mode", "2D")
        view_mode = (
            st.segmented_control(
                "View",
                ["2D", "3D"],
                key="view_mode",
                format_func=lambda m: {"2D": "2D map", "3D": "3D airspace"}[m],
            )
            or "2D"
        )
        prev_view = st.session_state.get("prev_view_mode")
        if prev_view is not None and prev_view != view_mode and view_mode == "2D":
            st.session_state["jump_seq"] = st.session_state.get("jump_seq", 0) + 1
        st.session_state["prev_view_mode"] = view_mode

        if hi:
            moments = st.expander("More moments", expanded=not tour)
            hi_items = list(hi.items())
            for start in range(0, len(hi_items), 2):
                b_cols = moments.columns(2)
                for offset, (kind, wid) in enumerate(hi_items[start : start + 2]):
                    lbl = _HIGHLIGHT_LABELS.get(kind, kind)
                    if b_cols[offset].button(
                        lbl,
                        key=f"hi_{split}_{kind}",
                        width="stretch",
                        help=_HIGHLIGHT_HELP.get(kind),
                    ):
                        _jump_to_window(wid, catalog, split)
                        st.session_state["jump_seq"] = st.session_state.get("jump_seq", 0) + 1
                        st.rerun()

    # Valid frame bounds
    valid_times = sdata.window_times(chosen_aircraft)
    track = sdata.tracks[chosen_aircraft]
    all_times = valid_times if len(valid_times) else track.frames
    t_min, t_max = int(all_times[0]), int(all_times[-1])
    f_state = f"frame_{split}"
    skey_slider = f"slider_{split}_{chosen_scene}_{chosen_aircraft}"
    if f_state not in st.session_state or not (t_min <= st.session_state[f_state] <= t_max):
        default_t = int(all_times[len(all_times) // 3])
        st.session_state[f_state] = default_t
        st.session_state[skey_slider] = default_t

    # ---------------------------------------- CENTER: Timeline + Runway-Centred 2D/3D Map
    with center_col:
        step = next((t for t in tour if t.kind == st.session_state.get("tour_step")), None)
        if step is not None and scene_key_of(hi[step.kind])[:2] == (chosen_scene, chosen_aircraft):
            st.info(step.text, title=step.title, icon=":material/flight:")
        st.caption(
            "**How to read:** dark line = where the aircraft has been · "
            ":blue[blue dashes] = what it really did in the next 2 minutes · "
            "coloured lines = each model's prediction, made from the last 11 s only · "
            "grey dots = physics, keep flying straight"
        )
        if view_mode == "3D":
            st.caption(
                "3D shows one instant: drag to rotate, scroll to zoom, step in time with the "
                "buttons or the slider."
            )
            b1, b2, b3, b4, b5 = st.columns([1.05, 0.85, 0.85, 1.05, 4.2])
            cur_val = int(np.clip(st.session_state[f_state], t_min, t_max))
            step_delta: int | None = None
            if b1.button("-10s", width="stretch"):
                step_delta = -10
            elif b2.button("-1s", width="stretch"):
                step_delta = -1
            elif b3.button("+1s", width="stretch"):
                step_delta = 1
            elif b4.button("+10s", width="stretch"):
                step_delta = 10
            if step_delta is not None:
                new_val = int(np.clip(cur_val + step_delta, t_min, t_max))
                st.session_state[f_state] = new_val
                st.session_state[skey_slider] = new_val
                st.rerun()
            if skey_slider not in st.session_state or not (
                t_min <= int(st.session_state[skey_slider]) <= t_max
            ):
                st.session_state[skey_slider] = cur_val
            t_cur = int(
                b5.slider(
                    "Frame t (s)",
                    min_value=t_min,
                    max_value=t_max,
                    key=skey_slider,
                    label_visibility="collapsed",
                )
            )
            st.session_state[f_state] = t_cur
        else:
            t_cur = int(np.clip(st.session_state[f_state], t_min, t_max))

        telem = aircraft_telemetry(sdata, windows, chosen_aircraft, t_cur)
        whatif_preds_all: dict[str, np.ndarray] | None = None
        whatif_wind: tuple[float, float] | None = None

        with left_col:
            c_cfg1, c_cfg2 = st.columns(2)
            with c_cfg1:
                with st.popover("Wind & Plan B", width="stretch"):
                    if telem.get("present") and telem.get("window_row") is not None:
                        orig_wx, orig_wy = telem["wind_x"], telem["wind_y"]
                        use_whatif = st.checkbox("Enable live wind what-if", value=False)
                        new_wx = st.slider(
                            "Along-runway wind_x (m/s)",
                            min_value=-8.0,
                            max_value=8.0,
                            value=float(round(orig_wx, 1)),
                            step=0.5,
                        )
                        new_wy = st.slider(
                            "Crosswind wind_y (m/s)",
                            min_value=-8.0,
                            max_value=8.0,
                            value=float(round(orig_wy, 1)),
                            step=0.5,
                        )
                        ws = wind_summary(new_wx, new_wy)
                        landing_txt = ws["landing"] or "calm"
                        side_txt = ws["pattern_side"] or "either"
                        st.caption(
                            f"{ws['speed_mps']:.1f} m/s ({ws['speed_kt']:.0f} kt) · "
                            f"Land `{landing_txt}` · Pattern `{side_txt}`"
                        )
                        wind_runs = [
                            chosen_runs[m]
                            for m in selected_models
                            if m in chosen_runs and model_uses_wind(chosen_runs[m])
                        ]
                        st.caption(
                            "Re-runs the selected models on this window with another wind "
                            "(dash-dot ★). Our ablation found that the raw wind does not "
                            "make predictions more accurate: removing it improved every model "
                            "on the test set (report §7.7). The models mostly read it as the "
                            "runway in use."
                        )
                        if not wind_runs:
                            st.info(
                                "None of the selected models uses the wind "
                                "(physics and ensembles are not re-run)."
                            )
                        elif use_whatif:
                            whatif_preds_all = {}
                            whatif_wind = (new_wx, new_wy)
                            win_rows = [
                                sdata.lookup[(chosen_aircraft, int(wt))] for wt in valid_times
                            ]
                            for run in wind_runs:
                                try:
                                    mdl = _cached_model(str(run.run_dir), str(cache_dir))
                                    if view_mode == "2D" and win_rows:
                                        x_mod = with_wind(
                                            windows.X[win_rows],
                                            mdl.context.feature_names,
                                            new_wx,
                                            new_wy,
                                        )
                                        offs = mdl.predict(x_mod)
                                        full_pred = np.zeros_like(windows.P_true)
                                        full_pred[win_rows] = (
                                            windows.p_last[win_rows, None, :].astype(np.float64)
                                            + offs
                                        ).astype(np.float32)
                                        whatif_preds_all[run.model] = full_pred
                                    else:
                                        row_idx = int(telem["window_row"])
                                        x_win = windows.X[row_idx : row_idx + 1]
                                        x_mod = with_wind(
                                            x_win, mdl.context.feature_names, new_wx, new_wy
                                        )
                                        off = mdl.predict(x_mod)[0]
                                        whatif_preds_all[run.model] = windows.p_last[row_idx] + off
                                except Exception as exc:
                                    st.warning(f"{run.model}: {exc}")
                    else:
                        st.info("Move to a frame with a prediction window to test live wind.")

                    st.divider()
                    if st.button("Build Offline Plan B HTML", width="stretch"):
                        anim_fig = scene_animation_2d(
                            sdata,
                            windows,
                            chosen_aircraft,
                            predictions,
                            obs_len=data_cfg.obs_len,
                            pred_step=data_cfg.pred_step,
                            step_s=2,
                            initial_t=t_cur,
                            whatif_predictions=whatif_preds_all,
                            whatif_wind=whatif_wind,
                        )
                        html_bytes = anim_fig.to_html(
                            include_plotlyjs=True,
                            auto_play=False,
                            config=PLOTLY_CONFIG,
                        ).encode("utf-8")
                        fname = f"trajair_plan_b_{chosen_scene[0]}_scene{chosen_scene[2]}.html"
                        st.download_button(
                            "Download HTML",
                            data=html_bytes,
                            file_name=fname,
                            mime="text/html",
                            width="stretch",
                        )

            with c_cfg2:
                with st.popover("Models & Split", width="stretch"):
                    new_exp = st.selectbox(
                        "Experiment", experiments, index=experiments.index(experiment)
                    )
                    exp_unlocked = test_unlocked(new_exp)
                    split_opts = ["val", "test"] if exp_unlocked else ["val"]
                    new_split = st.radio(
                        "Split",
                        split_opts,
                        horizontal=True,
                        index=split_opts.index(split) if split in split_opts else 0,
                    )
                    new_models = st.multiselect(
                        "Models",
                        available_models,
                        default=selected_models,
                        format_func=lambda m: model_info(m).label,
                    )
                    if new_exp != experiment or new_split != split or new_models != selected_models:
                        st.session_state["cfg_exp"] = new_exp
                        st.session_state["cfg_split"] = new_split
                        st.session_state["cfg_models"] = new_models or available_models
                        st.rerun()

        if view_mode == "2D":
            span_s = max(1, t_max - t_min)
            step_s = 1 if span_s <= 200 else (2 if span_s <= 900 else 3)
            anim_key = (
                experiment,
                split,
                chosen_scene,
                chosen_aircraft,
                tuple(sorted(predictions)),
                whatif_wind,
                st.session_state.get("jump_seq", 0),
            )
            cached_anim = st.session_state.get("anim_2d_cache")
            if cached_anim and cached_anim.get("key") == anim_key:
                fig = cached_anim["fig"]
            else:
                fig = scene_animation_2d(
                    sdata,
                    windows,
                    chosen_aircraft,
                    predictions,
                    obs_len=data_cfg.obs_len,
                    pred_step=data_cfg.pred_step,
                    step_s=step_s,
                    initial_t=t_cur,
                    whatif_predictions=whatif_preds_all,
                    whatif_wind=whatif_wind,
                    height=590,
                )
                st.session_state["anim_2d_cache"] = {"key": anim_key, "fig": fig}
            _chart(fig, key=f"main_sim_2D_{chosen_scene}_{chosen_aircraft}")
        else:
            row_idx = telem.get("window_row")
            whatif_row = (
                {
                    m: (arr[int(row_idx)] if arr.ndim == 3 else arr)
                    for m, arr in whatif_preds_all.items()
                }
                if whatif_preds_all and row_idx is not None
                else None
            )
            fig = scene_figure_3d(
                sdata,
                windows,
                chosen_aircraft,
                t_cur,
                predictions,
                obs_len=data_cfg.obs_len,
                pred_step=data_cfg.pred_step,
                camera_preset="side",
                whatif_predictions=whatif_row,
                whatif_wind=whatif_wind,
                height=560,
            )
            _chart(fig, key="main_sim_3D")

    # ---------------------------------------- RIGHT: Live-Synced Telemetry & Charts
    with right_col:
        _render_right_panel(
            sdata,
            windows,
            chosen_aircraft,
            f_state,
            t_min,
            t_max,
            predictions,
            data_cfg,
            whatif_preds_all,
            sync_from_2d=(view_mode == "2D"),
        )


# --------------------------------------------------------------------------- Tab 2: Results


def _fmt_ci(row: pd.Series) -> str:
    """Format the 95% scene-bootstrap interval of a leaderboard row's ADE."""
    low, high = row.get("ade_low"), row.get("ade_high")
    return f"{low:.3f}–{high:.3f}" if pd.notna(low) and pd.notna(high) else "—"


def _short_label(label: str) -> str:
    """Shorten an ensemble's label for narrow tables (``Ens. NN+LGBM (3 seeds)``)."""
    if not label.startswith("Ensemble: "):
        return label
    short = label.replace("Ensemble: networks", "Ens. NN").replace(" + LightGBM", "+LGBM")
    return short.replace(" + k-NN", "+kNN")


def _fmt_pm(mean: float, std: float, n_runs: int) -> str:
    """Format a mean, with its seed standard deviation when there are several runs."""
    if pd.isna(mean):
        return "—"
    return f"{mean:.3f} ± {std:.3f}" if n_runs > 1 and pd.notna(std) else f"{mean:.3f}"


def _render_results_tab(experiment: str, split: str, runs: list, data_cfg) -> None:
    """Render the report's results: leaderboard, horizons, cost, comparisons, traffic.

    Every number comes from the generated tables (``results/*.csv``) or the runs' and
    ensembles' ``metrics.json``, never typed by hand, so the app and the report agree.
    """
    board = results_leaderboard(split, experiment)
    split_name = "test" if split == "test" else "validation"
    if board.empty:
        st.info(f"No generated results for `{experiment}` on `{split}` (run `trajair aggregate`).")
        return

    c_top1, c_top2 = st.columns([1.45, 1.0])
    with c_top1:
        st.markdown(
            f"**Accuracy and cost on the {split_name} set** "
            "*(networks: mean ± std of 3 seeds; 95% interval over resampled scenes)*"
        )
        rows = []
        for _, r in board.iterrows():
            n_runs = int(r["n_runs"])
            rows.append(
                {
                    "Model": _short_label(str(r["label"])),
                    "Runs": n_runs,
                    "ADE (km)": _fmt_pm(r["ade"], r["ade_std"], n_runs),
                    "95% interval": _fmt_ci(r),
                    "FDE (km)": _fmt_pm(r["fde"], r["fde_std"], n_runs),
                    "Horizontal": f"{r['ade_horiz']:.3f}",
                    "Vertical": f"{r['err_z']:.3f}",
                    "Params": f"{int(r['n_params']):,}" if pd.notna(r["n_params"]) else "—",
                    "CPU ms": f"{r['cpu_ms']:.3g}" if pd.notna(r["cpu_ms"]) else "—",
                }
            )
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            height=545,
            column_config={"Model": st.column_config.TextColumn(width="medium")},
        )

    with c_top2:
        st.markdown("**Published results** *(best of 5 predictions, test; ours: 1 prediction)*")
        lit = pd.DataFrame(LITERATURE_BENCHMARKS)
        st.dataframe(
            pd.DataFrame(
                {
                    "Published model": lit["model"],
                    "ADE (km)": lit["ade_km"].map(lambda v: f"{v:.2f}"),
                    "FDE (km)": lit["fde_km"].map(lambda v: f"{v:.2f}"),
                    "Scored": lit["protocol"],
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Best of 5 keeps the guess closest to the true future, which favours multimodal "
            "models. Constant velocity makes 5 identical guesses: it is the exact anchor "
            "(published 1.86 km)."
        )
        st.markdown("**Which differences are real?** *(paired, 95% interval over scenes)*")
        comp = results_comparisons(split, experiment)
        if not comp.empty:
            st.dataframe(
                pd.DataFrame(
                    {
                        "Comparison (A − B)": comp["comparison"].map(_short_label),
                        "Δ ADE (km)": comp["delta_ade"].map(lambda v: f"{v:+.3f}"),
                        "95% interval": [
                            f"{lo:+.3f} … {hi:+.3f}"
                            for lo, hi in zip(comp["delta_low"], comp["delta_high"], strict=True)
                        ],
                        "Real?": comp["significant"].map({True: "yes", False: "no"}),
                    }
                ),
                hide_index=True,
                width="stretch",
            )

    shown = [*runs, EnsembleRun(BEST_ENSEMBLE)]
    c1, c2 = st.columns([1.25, 1.0])
    with c1:
        hdf = horizon_table(shown, split, pred_step=data_cfg.pred_step)
        u1, u2 = st.columns(2)
        unit = u1.radio("Unit", ["km", "m"], horizontal=True)
        rel = u2.checkbox(
            "Relative to physics (%)",
            value=False,
            help="Error change relative to constant velocity at each horizon.",
        )
        _chart(horizon_comparison_figure(hdf, unit=unit, relative_to_physics=rel))
    with c2:
        _chart(accuracy_vs_latency_figure(board))

    b1, b2 = st.columns(2)
    with b1:
        _chart(traffic_figure(board))
    with b2:
        wdf = grouped_table(shown, split, "by_week")
        _chart(grouped_breakdown_figure(wdf, metric="ade", title="ADE per recorded week"))

    hist = history_table(runs)
    if not hist.empty:
        metric_col = st.selectbox(
            "Training metric",
            [c for c in ("val_ade", "val_fde", "val_loss", "train_loss", "lr") if c in hist],
        )
        _chart(training_curves_figure(hist, metric=metric_col))


# --------------------------------------------------------------------------- Tab 3: Ablations


def _render_ablations_tab() -> None:
    """Render the ablation results of the report (§7.7): figure and gains with intervals."""
    st.markdown(
        "**Does more information help?** Each variant changes one thing (history 30/60 s, "
        "nearest aircraft, noise augmentation, no wind), then the factors that helped are "
        "combined and a larger re-tuned network is tried. Every variant is compared with its "
        "reference on the same validation windows (47,263 windows, 63 scenes); a positive "
        "gain is a lower error. The decision rule was fixed before running: a gain of at "
        "least 0.005 km, larger than the seed spread."
    )
    left, right = st.columns([1.15, 1.0], gap="medium")
    with left:
        if ABLATIONS_FIGURE.is_file():
            st.image(str(ABLATIONS_FIGURE), width="stretch")
        else:
            st.info("Run `trajair figures` to draw the ablation figure.")
    with right:
        gains = ablation_gains()
        if gains.empty:
            st.info("No ablation results (`results/ablations.csv`).")
            return
        st.dataframe(
            pd.DataFrame(
                {
                    "Variant": gains["variant"],
                    "Model": gains["model"],
                    "Gain (km)": gains["gain_km"].map(lambda v: f"{v:+.3f}"),
                    "95% interval": [
                        f"{lo:+.3f} … {hi:+.3f}"
                        for lo, hi in zip(gains["gain_low"], gains["gain_high"], strict=True)
                    ],
                    "Real?": gains["significant"].map({True: "yes", False: "no"}),
                }
            ),
            hide_index=True,
            width="stretch",
            height=560,
        )
        st.caption(
            "Main finding: more inputs do not help the networks; removing the wind helps "
            "every model on the test set (report §7.7)."
        )


# --------------------------------------------------------------------------- Tab 4: EDA


def _render_eda_tab(cache_dir: Path, data_cfg) -> None:
    """Render interactive KBTP traffic explorer, cache summary, and EDA figures."""
    summary = cache_summary(cache_dir)
    left, right = st.columns([1.35, 1.0], gap="medium")

    with left:
        c1, c2, c3 = st.columns(3)
        w_filt = c1.selectbox(
            "Wind filter (runway side)",
            ["all", "wind_pos", "wind_neg", "calm"],
            format_func=lambda k: {
                "all": "All winds",
                "wind_pos": "wind_x > +1 m/s (y < 0)",
                "wind_neg": "wind_x < -1 m/s (y > 0)",
                "calm": "Calm (|wind_x| <= 1)",
            }[k],
        )
        s_filt = c2.selectbox(
            "Speed filter (11 m/s)",
            ["airborne", "ground", "all"],
            format_func=lambda k: {
                "airborne": "Airborne (>= 11 m/s)",
                "ground": "Ground (< 11 m/s)",
                "all": "All points",
            }[k],
        )
        is_3d = c3.checkbox("3D view", value=False)
        eda_pts = _cached_eda_points(tuple(data_cfg.weeks))
        _chart(
            eda_traffic_map_figure(eda_pts, wind_filter=w_filt, speed_filter=s_filt, view_3d=is_3d)
        )

    with right:
        st.markdown("**Window Cache Summary** *(4 recorded weeks: Sep 2020 – Apr 2021)*")
        win_df = pd.DataFrame(summary["windows"]).T.rename(columns=week_label)
        st.dataframe(win_df, width="stretch")
        if EDA_FIGURES.is_dir():
            figs = sorted(EDA_FIGURES.glob("*.png"))
            if figs:
                chosen_png = st.selectbox("Saved EDA figure", figs, format_func=lambda p: p.name)
                st.image(str(chosen_png), width="stretch")


# --------------------------------------------------------------------------- Tab 5: Project & Plan


def _render_project_tab(split: str) -> None:
    """Render concise project overview and live EXECUTION_PLAN progress."""
    board = results_leaderboard(split)
    by_model = board.set_index("model") if not board.empty else pd.DataFrame()
    neutral = {"delta_color": "off", "delta_arrow": "off"}
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Input", "11 s @ 1 Hz", "track + wind", **neutral)
    k2.metric("Output", "12 points (120 s)", "offsets from p(t), km", **neutral)
    k3.metric("Split", "Whole scenes", "test used once, at the end", **neutral)
    for column, name, label in (
        (k4, "constant_velocity", "Physics"),
        (k5, BEST_ENSEMBLE, "Best ensemble"),
    ):
        if name in by_model.index:
            r = by_model.loc[name]
            column.metric(
                f"{label} ({split})", f"{r['ade']:.3f} km ADE", f"{r['fde']:.3f} km FDE", **neutral
            )

    prog = plan_progress()
    if not prog.empty:
        done = int((prog["status"] == "done").sum())
        total = len(prog)
        pct = 100 * done / total
        st.progress(done / total, text=f"Execution plan: {done} / {total} steps ({pct:.0f}%)")
        st.dataframe(prog, hide_index=True, width="stretch", height=420)


# --------------------------------------------------------------------------- main


def main() -> None:
    """Run the Streamlit TrajAir application."""
    st.set_page_config(
        page_title="TrajAir Forecasting — 2D/3D Demo",
        page_icon="✈️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    experiments = list_experiments(RUNS_ROOT)
    if not experiments:
        st.error("No experiments found under `runs/`.")
        return

    data_cfg = default_data_config()
    try:
        cache_dir = cache_dir_for(data_cfg)
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    experiment = st.session_state.get("cfg_exp", experiments[0])
    if experiment not in experiments:
        experiment = experiments[0]
    unlocked = test_unlocked(experiment)
    split = st.session_state.get("cfg_split", "test" if unlocked else "val")
    if not unlocked:
        split = "val"

    all_runs = discover_runs(experiment, RUNS_ROOT)
    compat_runs, _ = compatible_runs(all_runs, cache_dir)
    chosen_runs = one_run_per_model(compat_runs, seed=1)
    available_models = list(chosen_runs.keys())
    if ensemble_available(BEST_ENSEMBLE, experiment, split):
        available_models.append(BEST_ENSEMBLE)
    defaults = [m for m in DEFAULT_MODELS if m in available_models] or available_models
    selected_models = st.session_state.get("cfg_models", defaults)
    selected_models = [m for m in selected_models if m in available_models] or defaults

    _render_topbar(experiment, split, unlocked, selected_models)

    windows = _cached_windows(str(cache_dir), split)
    points = _cached_points(tuple(data_cfg.weeks))

    tab_labels = ["2D / 3D Replay", "Models & Results", "Ablations", "Data & EDA", "Project"]
    tab1, tab2, tab3, tab4, tab5 = st.tabs(tab_labels)

    with tab1:
        _render_simulation_tab(
            experiment,
            experiments,
            split,
            cache_dir,
            windows,
            points,
            chosen_runs,
            available_models,
            selected_models,
            data_cfg,
        )
    with tab2:
        _render_results_tab(experiment, split, all_runs, data_cfg)
    with tab3:
        _render_ablations_tab()
    with tab4:
        _render_eda_tab(cache_dir, data_cfg)
    with tab5:
        _render_project_tab(split)


if __name__ == "__main__":
    main()

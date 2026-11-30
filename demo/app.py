"""Interactive 2D/3D Streamlit demo for TrajAir trajectory forecasting (Phase 5).

Launch offline from the repository root::

    uv run streamlit run demo/app.py
"""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from demo.core import (  # noqa: E402
    ABLATION_SPECS,
    DATA_ROOT,
    EDA_FIGURES,
    LITERATURE_BENCHMARKS,
    MODELS,
    RUNS_ROOT,
    ablation_comparison_table,
    airborne_points,
    aircraft_telemetry,
    cache_dir_for,
    cache_summary,
    compatible_runs,
    default_data_config,
    discover_runs,
    figure_windows,
    grouped_table,
    highlights,
    history_table,
    horizon_table,
    icao,
    list_experiments,
    load_all_points,
    load_model,
    load_predictions,
    load_windows,
    model_info,
    model_uses_wind,
    one_run_per_model,
    plan_progress,
    runs_table,
    scene_catalog,
    scene_data,
    scene_key_of,
    summary_table,
    test_unlocked,
    wind_summary,
    window_errors,
    with_wind,
)
from demo.plots import (  # noqa: E402
    ablation_comparison_figure,
    accuracy_vs_cost_figure,
    altitude_profile_figure,
    eda_traffic_map_figure,
    grouped_breakdown_figure,
    horizon_comparison_figure,
    horizontal_vertical_figure,
    scene_animation_2d,
    scene_figure_2d,
    scene_figure_3d,
    training_curves_figure,
    window_horizon_figure,
)
from trajair_forecasting.data.windows import WindowSet  # noqa: E402

# --------------------------------------------------------------------------- i18n text helpers

_TEXT: dict[str, dict[str, str]] = {
    "fr": {
        "subtitle": (
            "Prévision de trajectoires d'avions autour d'un aérodrome non contrôlé "
            "(Pittsburgh-Butler KBTP) · De la physique au Deep Learning"
        ),
        "tab_sim": "🎬 Simulation 2D / 3D",
        "tab_results": "📊 Modèles & Résultats",
        "tab_abl": "🔬 Ablations",
        "tab_eda": "🗺️ Données & EDA",
        "tab_plan": "📋 Projet & Avancement",
        "lang_label": "Langue / Language",
        "exp_label": "Expérience",
        "split_label": "Jeu d'évaluation",
        "seed_label": "Seed préféré",
        "models_label": "Modèles affichés",
        "test_locked": "🔒 Jeu de test verrouillé (`test_unlocked: false`)",
        "test_unlocked": "🔓 Jeu de test déverrouillé",
        "view_mode": "Mode d'affichage",
        "moments_title": "Moments remarquables (accès direct)",
        "whatif_title": "Simulation « Et si… » (Contrôle du vent en direct)",
        "plan_b_title": "Plan B hors-ligne (Soutenance)",
    },
    "en": {
        "subtitle": (
            "Aircraft trajectory forecasting around a non-towered airport "
            "(Pittsburgh-Butler KBTP) · From physics to Deep Learning"
        ),
        "tab_sim": "🎬 2D / 3D Replay",
        "tab_results": "📊 Models & Results",
        "tab_abl": "🔬 Ablations",
        "tab_eda": "🗺️ Data & EDA",
        "tab_plan": "📋 Project & Progress",
        "lang_label": "Language / Langue",
        "exp_label": "Experiment",
        "split_label": "Evaluation split",
        "seed_label": "Preferred seed",
        "models_label": "Displayed models",
        "test_locked": "🔒 Test split locked (`test_unlocked: false`)",
        "test_unlocked": "🔓 Test split unlocked",
        "view_mode": "View mode",
        "moments_title": "Key moments (one-click jump)",
        "whatif_title": '"What-if" live wind simulator',
        "plan_b_title": "Offline Plan B Export",
    },
}

_HIGHLIGHT_LABELS: dict[str, tuple[str, str]] = {
    "turning": ("🔄 Virage (turning)", "🔄 Turning"),
    "straight": ("➡️ Ligne droite (straight)", "➡️ Straight"),
    "climbing": ("🛫 Montée (climbing)", "🛫 Climbing"),
    "descending": ("🛬 Descente (descending)", "🛬 Descending"),
    "learning_wins": ("🧠 L'IA bat la physique", "🧠 Learning wins"),
    "physics_wins": ("📐 Physique meilleure", "📐 Physics wins"),
    "disagree": ("⚡ Modèles en désaccord", "⚡ Models disagree"),
    "all_fail": ("⚠️ Cas difficile (tous)", "⚠️ All models struggle"),
    "all_good": ("✅ Cas facile (tous)", "✅ All models accurate"),
    "physics_fails": ("💥 Physique en difficulté", "💥 Physics fails"),
}


def _t(lang: str, key: str) -> str:
    """Return localized UI text."""
    return _TEXT[lang][key]


# --------------------------------------------------------------------------- cached loaders


@st.cache_data(show_spinner="Loading TrajAir flight tracks...")
def _cached_points(weeks: tuple[str, ...]) -> pd.DataFrame:
    """Load and cache all scene points once per session."""
    return load_all_points(DATA_ROOT, list(weeks))


@st.cache_data(show_spinner="Loading cached windows...")
def _cached_windows(cache_dir_str: str, split: str) -> WindowSet:
    """Load and cache split window arrays and metadata."""
    return load_windows(Path(cache_dir_str), split)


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


# --------------------------------------------------------------------------- Tab 1: Simulation


def _render_simulation_tab(
    lang: str,
    experiment: str,
    split: str,
    cache_dir: Path,
    windows: WindowSet,
    points: pd.DataFrame,
    chosen_runs: dict[str, object],
    selected_models: list[str],
    data_cfg,
) -> None:
    """Render the interactive 2D/3D flight replay, telemetry, What-If wind and Plan B."""
    is_fr = lang == "fr"
    catalog = _cached_catalog(str(cache_dir), split, tuple(data_cfg.weeks))
    if catalog.empty:
        st.warning("No scenes found in this split.")
        return

    predictions, issues = _get_predictions(chosen_runs, selected_models, split, windows, cache_dir)
    for mname, reason in issues.items():
        st.warning(f"{model_info(mname).label}: predictions unavailable ({reason})")

    # Compute highlights on loaded predictions
    per_window_ade = {
        mname: window_errors(pos, windows.P_true).mean(axis=-1)
        for mname, pos in predictions.items()
    }
    fixed = figure_windows(cache_dir) if split == "val" else {}
    hi = highlights(windows.meta, per_window_ade, fixed=fixed)

    # Quick-jump highlights bar
    if hi:
        st.markdown(f"**{_t(lang, 'moments_title')}**")
        cols = st.columns(min(5, len(hi)))
        for idx, (kind, wid) in enumerate(hi.items()):
            label = _HIGHLIGHT_LABELS.get(kind, (kind, kind))[0 if is_fr else 1]
            if cols[idx % len(cols)].button(label, key=f"hi_{split}_{kind}", width="stretch"):
                _jump_to_window(wid, catalog, split)
                st.rerun()

    st.divider()

    # Scene & aircraft selection controls
    ctrl1, ctrl2, ctrl3 = st.columns([2.2, 1.5, 1.5])
    sort_mode = ctrl1.selectbox(
        "Tri des scènes" if is_fr else "Sort scenes",
        ["rich", "traffic", "chronological"],
        format_func=lambda x: {
            "rich": "Plus riches en trafic (multi-avions)" if is_fr else "Richest traffic first",
            "traffic": "Part de trafic proche (< 2 km)" if is_fr else "Traffic share (< 2 km)",
            "chronological": "Semaine & numéro de scène" if is_fr else "Week & scene number",
        }[x],
    )
    ordered_cat = catalog.copy()
    if sort_mode == "rich":
        ordered_cat = ordered_cat.sort_values(
            ["max_simultaneous", "n_predicted", "n_windows"], ascending=False
        )
    elif sort_mode == "traffic":
        ordered_cat = ordered_cat.sort_values(["traffic_share", "n_windows"], ascending=False)
    else:
        ordered_cat = ordered_cat.sort_values(["week", "scene"])

    scene_keys = [
        (str(r["week"]), str(r["source_split"]), int(r["scene"])) for _, r in ordered_cat.iterrows()
    ]
    scene_labels = {
        (str(r["week"]), str(r["source_split"]), int(r["scene"])): (
            f"{r['week']} · scene {int(r['scene'])} | "
            f"{int(r['n_aircraft'])} ac (max {int(r['max_simultaneous'])} sim.) · "
            f"{int(r['duration_s'])}s · {int(r['n_windows'])} win"
        )
        for _, r in ordered_cat.iterrows()
    }

    skey_state = f"scene_{split}"
    if st.session_state.get(skey_state) not in scene_labels:
        st.session_state[skey_state] = scene_keys[0]
    chosen_scene = ctrl1.selectbox(
        "Scène" if is_fr else "Scene",
        scene_keys,
        index=scene_keys.index(st.session_state[skey_state]),
        format_func=lambda k: scene_labels[k],
    )
    st.session_state[skey_state] = chosen_scene

    sdata = scene_data(windows, points, chosen_scene)
    pred_aircraft = [aid for aid in sdata.tracks if len(sdata.window_times(aid)) > 0]
    if not pred_aircraft:
        pred_aircraft = list(sdata.tracks)
    pred_aircraft.sort(key=lambda aid: len(sdata.window_times(aid)), reverse=True)

    aid_state = f"aircraft_{split}"
    if st.session_state.get(aid_state) not in pred_aircraft:
        st.session_state[aid_state] = pred_aircraft[0]
    chosen_aircraft = ctrl2.selectbox(
        "Avion suivi (ICAO)" if is_fr else "Focus aircraft (ICAO)",
        pred_aircraft,
        index=pred_aircraft.index(st.session_state[aid_state]),
        format_func=lambda a: f"{icao(a)} ({len(sdata.window_times(a))} win)",
    )
    st.session_state[aid_state] = chosen_aircraft

    view_mode = ctrl3.radio(
        _t(lang, "view_mode"),
        ["2D", "3D", "Anim2D"],
        horizontal=True,
        format_func=lambda m: {
            "2D": "2D Dessus" if is_fr else "2D Top",
            "3D": "3D Espace" if is_fr else "3D Airspace",
            "Anim2D": "▶ Anim 2D" if is_fr else "▶ Anim 2D",
        }[m],
    )

    # Layer toggles & camera
    opt1, opt2, opt3, opt4 = st.columns(4)
    show_past = opt1.checkbox("Trajectoire passée" if is_fr else "Past track", value=True)
    show_truth = opt2.checkbox("Vrai futur (120 s)" if is_fr else "True future (120 s)", value=True)
    show_other = opt3.checkbox("Autres avions" if is_fr else "Other aircraft", value=True)
    if view_mode == "3D":
        cam = opt4.selectbox(
            "Caméra 3D" if is_fr else "3D Camera",
            ["isometric", "approach", "side", "top"],
            format_func=lambda c: (
                {
                    "isometric": "Isométrique",
                    "approach": "Approche piste",
                    "side": "Profil latéral",
                    "top": "Vue de dessus",
                }[c]
                if is_fr
                else c.capitalize()
            ),
        )
        show_stems = True
    else:
        cam = "isometric"
        show_stems = False

    # Time scrubber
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

    if view_mode != "Anim2D":
        b1, b2, b3, b4, b5 = st.columns([1, 1, 1, 1, 6])
        cur_val = int(np.clip(st.session_state[f_state], t_min, t_max))
        step_delta: int | None = None
        if b1.button("⏮ -10s", width="stretch"):
            step_delta = -10
        elif b2.button("◀ -1s", width="stretch"):
            step_delta = -1
        elif b3.button("+1s ▶", width="stretch"):
            step_delta = 1
        elif b4.button("+10s ⏭", width="stretch"):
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
        t_cur = b5.slider(
            "Temps (s)" if is_fr else "Frame t (s)",
            min_value=t_min,
            max_value=t_max,
            key=skey_slider,
        )
        st.session_state[f_state] = int(t_cur)
    else:
        t_cur = int(st.session_state[f_state])

    # Telemetry & What-If Wind
    telem = aircraft_telemetry(sdata, windows, chosen_aircraft, t_cur)
    whatif_preds: dict[str, np.ndarray] | None = None
    whatif_wind: tuple[float, float] | None = None

    with st.expander(_t(lang, "whatif_title"), expanded=False):
        if telem.get("present") and telem.get("window_row") is not None:
            orig_wx, orig_wy = telem["wind_x"], telem["wind_y"]
            w1, w2, w3 = st.columns([2, 2, 1.5])
            use_whatif = w3.checkbox(
                "Activer simulation" if is_fr else "Enable what-if", value=False
            )
            new_wx = w1.slider(
                "Vent piste wind_x (m/s)" if is_fr else "Along-runway wind_x (m/s)",
                min_value=-8.0,
                max_value=8.0,
                value=float(round(orig_wx, 1)),
                step=0.5,
            )
            new_wy = w2.slider(
                "Vent travers wind_y (m/s)" if is_fr else "Crosswind wind_y (m/s)",
                min_value=-8.0,
                max_value=8.0,
                value=float(round(orig_wy, 1)),
                step=0.5,
            )
            ws = wind_summary(new_wx, new_wy)
            landing_txt = ws["landing"] or ("calme" if is_fr else "calm")
            side_txt = ws["pattern_side"] or ("indifférent" if is_fr else "either side")
            st.caption(
                f"Vent simulé : {ws['speed_mps']:.1f} m/s ({ws['speed_kt']:.0f} kt) · "
                f"Atterrissage préférentiel : `{landing_txt}` · Circuit main gauche : `{side_txt}`"
                if is_fr
                else f"Simulated wind: {ws['speed_mps']:.1f} m/s ({ws['speed_kt']:.0f} kt) · "
                f"Landing: `{landing_txt}` · Left pattern: `{side_txt}`"
            )
            wind_runs = [
                chosen_runs[m]
                for m in selected_models
                if m in chosen_runs and model_uses_wind(chosen_runs[m])
            ]
            if not wind_runs:
                st.info(
                    "Aucun modèle utilisant le vent n'est encore entraîné "
                    "(la baseline physique ignore le vent). Dès que Ridge, MLP, GRU ou Transformer "
                    "seront disponibles, leurs prédictions s'ajusteront en direct ici !"
                    if is_fr
                    else "No wind-aware model is trained yet (physics ignores wind). "
                    "Once Ridge, MLP, GRU or Transformer are trained, live inference runs here."
                )
            elif use_whatif:
                row_idx = int(telem["window_row"])
                x_win = windows.X[row_idx : row_idx + 1]
                whatif_preds = {}
                whatif_wind = (new_wx, new_wy)
                for run in wind_runs:
                    try:
                        mdl = _cached_model(str(run.run_dir), str(cache_dir))
                        x_mod = with_wind(x_win, mdl.context.feature_names, new_wx, new_wy)
                        off = mdl.predict(x_mod)[0]
                        whatif_preds[run.model] = windows.p_last[row_idx] + off
                    except Exception as exc:
                        st.warning(f"{run.model}: {exc}")
        else:
            st.info(
                "Placez le curseur sur une seconde disposant d'une fenêtre de prédiction "
                "pour tester le vent."
                if is_fr
                else "Move to a frame with an active prediction window to run live wind what-if."
            )

    # Main 2D / 3D plot + Telemetry HUD side-by-side
    map_col, side_col = st.columns([2.4, 1.0])
    with map_col:
        if view_mode == "2D":
            fig = scene_figure_2d(
                sdata,
                windows,
                chosen_aircraft,
                t_cur,
                predictions,
                obs_len=data_cfg.obs_len,
                pred_step=data_cfg.pred_step,
                show_past=show_past,
                show_truth=show_truth,
                show_other=show_other,
                whatif_predictions=whatif_preds,
                whatif_wind=whatif_wind,
            )
        elif view_mode == "3D":
            fig = scene_figure_3d(
                sdata,
                windows,
                chosen_aircraft,
                t_cur,
                predictions,
                obs_len=data_cfg.obs_len,
                pred_step=data_cfg.pred_step,
                show_past=show_past,
                show_truth=show_truth,
                show_other=show_other,
                show_stems=show_stems,
                camera_preset=cam,
                whatif_predictions=whatif_preds,
            )
        else:
            anim_step = st.slider(
                "Pas d'animation (s)" if is_fr else "Animation step (s)",
                min_value=1,
                max_value=10,
                value=3,
            )
            fig = scene_animation_2d(
                sdata,
                windows,
                chosen_aircraft,
                predictions,
                obs_len=data_cfg.obs_len,
                step_s=anim_step,
            )
        st.plotly_chart(fig, width="stretch")

    with side_col:
        st.subheader("Télémétrie" if is_fr else "Flight Telemetry")
        if telem.get("present"):
            m1, m2 = st.columns(2)
            m1.metric(
                "Vitesse sol" if is_fr else "Speed",
                f"{telem['speed_mps']:.1f} m/s",
                f"{telem['speed_kt']:.0f} kt",
            )
            m2.metric("Altitude z", f"{telem['z_km']:.3f} km", f"{telem['z_ft']:.0f} ft")

            m3, m4 = st.columns(2)
            m3.metric(
                "Taux vertical" if is_fr else "Climb rate",
                f"{telem['climb_mps']:+.1f} m/s",
                f"{telem['climb_fpm']:+.0f} ft/min",
            )
            ws = wind_summary(telem["wind_x"], telem["wind_y"])
            m4.metric(
                "Vent" if is_fr else "Wind",
                f"{ws['speed_mps']:.1f} m/s",
                f"x={telem['wind_x']:+.1f}, y={telem['wind_y']:+.1f}",
            )

            traffic_badge = (
                f"⚠️ Trafic proche ({telem['nearest_km']:.2f} km, {telem['n_other']} autre(s))"
                if telem["with_traffic"]
                else f"🟢 Isolé ({telem['n_other']} autre(s) dans la scène)"
            )
            if not is_fr:
                traffic_badge = (
                    f"⚠️ With traffic ({telem['nearest_km']:.2f} km, {telem['n_other']} other)"
                    if telem["with_traffic"]
                    else f"🟢 Alone ({telem['n_other']} other in scene)"
                )
            st.caption(traffic_badge)

        row_idx = telem.get("window_row")
        if row_idx is not None and predictions:
            st.markdown("**Erreurs sur cette fenêtre**" if is_fr else "**Current window errors**")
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
                        "ADE (m)": round(float(dists.mean() * 1000.0), 0),
                        "FDE (m)": round(float(dists[-1] * 1000.0), 0),
                        "|dz| (m)": round(float(np.abs(p[:, 2] - truth[:, 2]).mean() * 1000.0), 0),
                    }
                )
            st.dataframe(pd.DataFrame(err_rows), hide_index=True, width="stretch")
        elif row_idx is None:
            st.info(
                "Pas de fenêtre de prédiction à cette seconde (fin de segment < 120s ou au sol)."
                if is_fr
                else "No prediction window at this frame (segment end < 120s or ground window)."
            )

    # Synced bottom row: Altitude profile + Current window horizon curve
    bot1, bot2 = st.columns(2)
    with bot1:
        alt_fig = altitude_profile_figure(
            sdata,
            windows,
            chosen_aircraft,
            t_cur,
            predictions,
            obs_len=data_cfg.obs_len,
            pred_step=data_cfg.pred_step,
            whatif_predictions=whatif_preds,
        )
        st.plotly_chart(alt_fig, width="stretch")

    with bot2:
        row_idx = telem.get("window_row")
        if row_idx is not None and predictions:
            truth = windows.P_true[int(row_idx)]
            win_preds = {m: arr[int(row_idx)] for m, arr in predictions.items()}
            wh_fig = window_horizon_figure(truth, win_preds, pred_step=data_cfg.pred_step)
            st.plotly_chart(wh_fig, width="stretch")
        else:
            st.info(
                "Sélectionnez un instant avec prédiction pour voir l'erreur "
                "par horizon (+10s..+120s)."
                if is_fr
                else "Select a frame with predictions to display per-horizon errors."
            )

    # Plan B Offline HTML export
    with st.expander(_t(lang, "plan_b_title"), expanded=False):
        st.write(
            "Génère une animation HTML autonome (zéro dépendance Python/réseau) pour la soutenance."
            if is_fr
            else "Generate a self-contained offline HTML animation for the defense."
        )
        step_exp = st.slider(
            "Pas d'export (s)" if is_fr else "Export frame step (s)", 1, 10, 2, key="exp_step"
        )
        if st.button("📦 Générer HTML hors-ligne" if is_fr else "📦 Build Offline HTML"):
            anim_fig = scene_animation_2d(
                sdata,
                windows,
                chosen_aircraft,
                predictions,
                obs_len=data_cfg.obs_len,
                step_s=step_exp,
            )
            html_bytes = anim_fig.to_html(include_plotlyjs=True, auto_play=False).encode("utf-8")
            fname = f"trajair_plan_b_{chosen_scene[0]}_scene{chosen_scene[2]}.html"
            st.download_button(
                "⬇️ Télécharger le fichier HTML" if is_fr else "⬇️ Download HTML",
                data=html_bytes,
                file_name=fname,
                mime="text/html",
            )


# --------------------------------------------------------------------------- Tab 2: Results


def _fmt_mean_std(row: pd.Series, col: str, seeds: int) -> str:
    """Format mean or mean ± std for leaderboard display."""
    mean_val = row.get(f"{col}_mean")
    if pd.isna(mean_val):
        return "—"
    if seeds == 1:
        return f"{mean_val:.3f}"
    std_val = row.get(f"{col}_std", 0.0)
    return f"{mean_val:.3f} ± {std_val:.3f}"


def _render_results_tab(
    lang: str,
    experiment: str,
    split: str,
    runs: list,
    data_cfg,
) -> None:
    """Render leaderboard, horizon curve, cost scatter, traffic/week breakdown & training curves."""
    is_fr = lang == "fr"
    table = runs_table(runs, split)
    summary = summary_table(table)

    st.subheader(
        "Échelle de modèles : Performances & Coûts"
        if is_fr
        else "Model Ladder: Accuracy & Computational Cost"
    )
    if summary.empty:
        st.info(f"No evaluated runs on `{split}` for experiment `{experiment}` yet.")
    else:
        display_rows = []
        present = {row["model"]: row for _, row in summary.iterrows()}
        for mname, minfo in MODELS.items():
            if mname in present:
                r = present[mname]
                seeds = int(r["n_seeds"])
                flops = r.get("flops_per_sample_mean")
                lat_cols = [c for c in r.index if c.startswith("profile.") and c.endswith("_mean")]
                lat_val = r.get(lat_cols[0]) if lat_cols else np.nan
                display_rows.append(
                    {
                        "Model": minfo.label,
                        "Family": minfo.family,
                        "Seeds": seeds,
                        "ADE (km)": _fmt_mean_std(r, "ade", seeds),
                        "FDE (km)": _fmt_mean_std(r, "fde", seeds),
                        "Horiz ADE": _fmt_mean_std(r, "ade_horiz", seeds),
                        "Vert |dz|": _fmt_mean_std(r, "err_z", seeds),
                        "Params": (
                            f"{int(r['n_params_mean']):,}"
                            if pd.notna(r.get("n_params_mean"))
                            else "0"
                        ),
                        "FLOPs": f"{int(flops):,}" if pd.notna(flops) else "—",
                        "Train (s)": (
                            f"{r['train_time_s_mean']:.1f}"
                            if pd.notna(r.get("train_time_s_mean"))
                            else "—"
                        ),
                        "Profile": f"{lat_val:.3f}" if pd.notna(lat_val) else "—",
                    }
                )
            else:
                display_rows.append(
                    {
                        "Model": minfo.label,
                        "Family": minfo.family,
                        "Seeds": 0,
                        "ADE (km)": "⏳ Pending",
                        "FDE (km)": "—",
                        "Horiz ADE": "—",
                        "Vert |dz|": "—",
                        "Params": "—",
                        "FLOPs": "—",
                        "Train (s)": "—",
                        "Profile": "—",
                    }
                )
        st.dataframe(pd.DataFrame(display_rows), hide_index=True, width="stretch")

    # Central figure: error by horizon + accuracy vs cost
    c1, c2 = st.columns([1.3, 1.0])
    with c1:
        hdf = horizon_table(runs, split, pred_step=data_cfg.pred_step)
        u1, u2 = st.columns(2)
        unit = u1.radio("Unité" if is_fr else "Unit", ["km", "m"], horizontal=True)
        rel = u2.checkbox("Gain % vs Physique" if is_fr else "% vs Physics", value=False)
        st.plotly_chart(
            horizon_comparison_figure(hdf, unit=unit, relative_to_physics=rel),
            width="stretch",
        )

    with c2:
        cost_opts = [
            col
            for col in summary.columns
            if col.endswith("_mean")
            and col not in ("ade_mean", "fde_mean", "ade_horiz_mean", "err_z_mean")
            and summary[col].notna().any()
        ]
        if cost_opts:
            x_col = st.selectbox(
                "Axe des coûts (X)" if is_fr else "Cost axis (X)",
                cost_opts,
                index=0,
            )
            log_x = st.checkbox("Échelle log (X)" if is_fr else "Log X-axis", value=True)
            st.plotly_chart(
                accuracy_vs_cost_figure(summary, x_col=x_col, y_col="ade_mean", log_x=log_x),
                width="stretch",
            )
        else:
            msg_cost = (
                "La courbe Précision vs Coût apparaîtra dès que plusieurs modèles "
                "avec paramètres/temps auront été évalués."
                if is_fr
                else "Accuracy vs Cost appears once models with cost metadata are evaluated."
            )
            st.info(msg_cost)

    # Breakdowns
    st.subheader("Analyses détaillées" if is_fr else "Detailed Breakdowns")
    b1, b2 = st.columns(2)
    with b1:
        tdf = grouped_table(runs, split, "by_traffic")
        t_title = "Isolé vs Avec trafic (< 2 km)" if is_fr else "Alone vs With Traffic (< 2 km)"
        st.plotly_chart(
            grouped_breakdown_figure(tdf, metric="ade", title=t_title),
            width="stretch",
        )
    with b2:
        wdf = grouped_table(runs, split, "by_week")
        w_title = "Performance par semaine (7days1..4)" if is_fr else "ADE by Week (7days1..4)"
        st.plotly_chart(
            grouped_breakdown_figure(wdf, metric="ade", title=w_title),
            width="stretch",
        )

    st.plotly_chart(horizontal_vertical_figure(summary), width="stretch")

    # Training dynamics
    hist = history_table(runs)
    st.subheader("Courbes d'apprentissage (Deep Learning)" if is_fr else "Training Dynamics")
    if hist.empty:
        st.info(
            "Pas encore de courbes multi-époques : les réseaux de neurones (MLP, GRU, Transformer) "
            "s'afficheront ici automatiquement après entraînement."
            if is_fr
            else "No multi-epoch training histories yet; MLP, GRU and Transformer will appear here."
        )
    else:
        metric_col = st.selectbox(
            "Métrique d'entraînement" if is_fr else "Training metric",
            [c for c in ("val_ade", "val_fde", "val_loss", "train_loss", "lr") if c in hist],
        )
        st.plotly_chart(training_curves_figure(hist, metric=metric_col), width="stretch")
        deep_runs = [r for r in runs if (r.run_dir / "figures").is_dir()]
        if deep_runs:
            chosen_r = st.selectbox(
                "Aperçu des fenêtres fixes par époque"
                if is_fr
                else "Per-epoch fixed validation snapshots",
                deep_runs,
                format_func=lambda r: f"{model_info(r.model).label} (seed {r.seed})",
            )
            pngs = sorted((chosen_r.run_dir / "figures").glob("*.png"))
            if pngs:
                chosen_fig = st.select_slider(
                    "Époque" if is_fr else "Epoch snapshot",
                    options=pngs,
                    value=pngs[-1],
                    format_func=lambda p: p.stem,
                )
                st.image(str(chosen_fig), width="stretch")

    # Literature context
    st.subheader("Contexte littérature (TrajAir)" if is_fr else "Literature Context")
    st.caption(
        "⚠️ Note méthodologique importante : Les modèles publiés (ASCENT, TrajAirNet, STG-CNN) "
        "évaluent en **best of 5 (minADE₅)**, alors que nos modèles font une prédiction unique "
        "**(K = 1)**. Seule la baseline Constant Velocity est directement comparable."
        if is_fr
        else "⚠️ Fair-comparison caveat: Published learned models report best-of-5 (minADE5), "
        "whereas our models are unimodal (K=1). Only Constant Velocity is directly comparable."
    )
    st.dataframe(pd.DataFrame(LITERATURE_BENCHMARKS), hide_index=True, width="stretch")


# --------------------------------------------------------------------------- Tab 3: Ablations


def _render_ablations_tab(lang: str, split: str) -> None:
    """Render planned and completed ablation studies."""
    is_fr = lang == "fr"
    st.subheader("Les 4 études d'ablation prévues" if is_fr else "Planned Ablation Studies")
    st.dataframe(pd.DataFrame(ABLATION_SPECS), hide_index=True, width="stretch")

    abl_df = ablation_comparison_table(split, RUNS_ROOT)
    if abl_df.empty:
        st.info(
            "Les expériences d'ablation (`runs/abl_*`) ne sont pas encore lancées (Phase 4). "
            "Elles apparaîtront ici automatiquement dès qu'elles seront exécutées."
            if is_fr
            else "No ablation runs (`runs/abl_*`) yet (Phase 4). Comparisons will appear here."
        )
        return

    metric_choice = st.radio(
        "Métrique" if is_fr else "Metric", ["ade_mean", "fde_mean"], horizontal=True
    )
    st.plotly_chart(ablation_comparison_figure(abl_df, metric=metric_choice), width="stretch")
    cols = [
        c
        for c in (
            "experiment",
            "label",
            "n_seeds",
            "ade_mean",
            "ade_std",
            "delta_ade_km",
            "fde_mean",
            "delta_fde_km",
        )
        if c in abl_df.columns
    ]
    st.dataframe(abl_df[cols], hide_index=True, width="stretch")


# --------------------------------------------------------------------------- Tab 4: EDA


def _render_eda_tab(lang: str, cache_dir: Path, data_cfg) -> None:
    """Render interactive KBTP traffic density explorer, cache summary, and EDA figures."""
    is_fr = lang == "fr"
    summary = cache_summary(cache_dir)

    st.subheader(
        "Carte interactive du trafic autour de la piste KBTP"
        if is_fr
        else "Interactive KBTP Airport Traffic Explorer"
    )
    c1, c2, c3 = st.columns(3)
    w_filt = c1.selectbox(
        "Filtre vent (démontre le sens de piste)" if is_fr else "Wind filter (runway side)",
        ["all", "wind_pos", "wind_neg", "calm"],
        format_func=lambda k: {
            "all": "Tous les vents" if is_fr else "All winds",
            "wind_pos": "wind_x > +1 m/s (circuit y < 0)" if is_fr else "wind_x > +1 m/s (y < 0)",
            "wind_neg": "wind_x < -1 m/s (circuit y > 0)" if is_fr else "wind_x < -1 m/s (y > 0)",
            "calm": "Vent calme (|wind_x| <= 1 m/s)" if is_fr else "Calm wind",
        }[k],
    )
    s_filt = c2.selectbox(
        "Filtre vitesse (D-ground = 11 m/s)" if is_fr else "Speed filter (D-ground = 11 m/s)",
        ["airborne", "ground", "all"],
        format_func=lambda k: {
            "airborne": "En vol (>= 11 m/s)" if is_fr else "Airborne (>= 11 m/s)",
            "ground": "Au sol (< 11 m/s)" if is_fr else "On ground (< 11 m/s)",
            "all": "Tout" if is_fr else "All points",
        }[k],
    )
    is_3d = c3.checkbox("Vue 3D de l'espace aérien" if is_fr else "3D airspace view", value=False)

    eda_pts = _cached_eda_points(tuple(data_cfg.weeks))
    st.plotly_chart(
        eda_traffic_map_figure(eda_pts, wind_filter=w_filt, speed_filter=s_filt, view_3d=is_3d),
        width="stretch",
    )

    st.subheader("Résumé du cache des fenêtres" if is_fr else "Window Cache Summary")
    win_df = pd.DataFrame(summary["windows"]).T
    st.dataframe(win_df, width="stretch")

    if EDA_FIGURES.is_dir():
        st.subheader("Figures de l'analyse exploratoire (EDA)" if is_fr else "Saved EDA Figures")
        captions = {
            "eda1_segment_lengths.png": "Durées des segments contigus (19.8% < 132s).",
            "eda2_traffic_map.png": "Carte de densité KBTP et circuits main gauche selon le vent.",
            "eda3_ground_speed.png": "Histogramme des vitesses : creux à 10.8 m/s -> seuil 11 m/s.",
            "eda4_ground_altitude.png": "Variation journalière d'altitude barométrique (244 m).",
            "eda6_wind.png": "Direction de piste vs signe du vent (97.9% face au vent).",
            "eda7_traffic.png": "Distance à l'avion le plus proche (29.8% à < 2 km).",
            "eda8_constant_velocity.png": "Validation de la baseline vitesse constante (EDA-8).",
        }
        figs = sorted(EDA_FIGURES.glob("*.png"))
        if figs:
            chosen_png = st.selectbox("Figure", figs, format_func=lambda p: p.name)
            if chosen_png.name in captions:
                st.caption(captions[chosen_png.name])
            st.image(str(chosen_png), width="stretch")


# --------------------------------------------------------------------------- Tab 5: Project & Plan


def _render_project_tab(lang: str) -> None:
    """Render non-technical project overview and live EXECUTION_PLAN progress."""
    is_fr = lang == "fr"
    st.subheader("Architecture & Protocole du projet" if is_fr else "Project Design & Protocol")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Entrée" if is_fr else "Input", "11 s @ 1 Hz", "8 features (dx..wind)")
    k2.metric("Sortie" if is_fr else "Output", "12 points (120 s)", "Offsets Δp (km)")
    k3.metric(
        "Split anti-fuite" if is_fr else "Anti-leakage split",
        "Scènes entières",
        "Val 15% · Skip 5 train",
    )
    k4.metric("Baseline physique" if is_fr else "Physics baseline", "1.810 km ADE", "4.155 km FDE")

    prog = plan_progress()
    if not prog.empty:
        st.subheader("Avancement du plan d'exécution" if is_fr else "Execution Plan Progress")
        done = int((prog["status"] == "done").sum())
        total = len(prog)
        pct = 100 * done / total
        st.progress(done / total, text=f"{done} / {total} steps completed ({pct:.0f}%)")
        st.dataframe(prog, hide_index=True, width="stretch")


# --------------------------------------------------------------------------- main


def main() -> None:
    """Run the Streamlit TrajAir application."""
    st.set_page_config(
        page_title="TrajAir Forecasting — 2D/3D Demo",
        page_icon="✈️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    with st.sidebar:
        lang = st.radio(
            "Langue / Language",
            ["fr", "en"],
            horizontal=True,
            format_func=lambda x: "🇫🇷 Français" if x == "fr" else "🇬🇧 English",
        )
        st.title("✈️ TrajAir-Forecasting")

        experiments = list_experiments(RUNS_ROOT)
        if not experiments:
            st.error("No experiments found under `runs/`.")
            return

        experiment = st.selectbox(_t(lang, "exp_label"), experiments, index=0)
        unlocked = test_unlocked(experiment)
        st.caption(_t(lang, "test_unlocked") if unlocked else _t(lang, "test_locked"))

        split_opts = ["val", "test"] if unlocked else ["val"]
        split = st.radio(_t(lang, "split_label"), split_opts, horizontal=True)

        seed = st.selectbox(_t(lang, "seed_label"), [1, 2, 3], index=0)

        data_cfg = default_data_config()
        try:
            cache_dir = cache_dir_for(data_cfg)
        except FileNotFoundError as exc:
            st.error(str(exc))
            return

        all_runs = discover_runs(experiment, RUNS_ROOT)
        compat_runs, incompat_runs = compatible_runs(all_runs, cache_dir)
        chosen_runs = one_run_per_model(compat_runs, seed=seed)
        available_models = list(chosen_runs.keys())
        selected_models = st.multiselect(
            _t(lang, "models_label"),
            available_models,
            default=available_models,
            format_func=lambda m: f"{model_info(m).label} (seed {chosen_runs[m].seed})",
        )
        if incompat_runs:
            n_inc = len(incompat_runs)
            st.caption(f"ℹ️ {n_inc} run(s) use a different cache (visible in Results/Ablations).")

        st.divider()
        st.caption(f"Cache: `{cache_dir.name}` · Offline ready")

    st.title("✈️ TrajAir — Interactive 2D/3D Trajectory Forecasting")
    st.caption(_t(lang, "subtitle"))

    windows = _cached_windows(str(cache_dir), split)
    points = _cached_points(tuple(data_cfg.weeks))

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            _t(lang, "tab_sim"),
            _t(lang, "tab_results"),
            _t(lang, "tab_abl"),
            _t(lang, "tab_eda"),
            _t(lang, "tab_plan"),
        ]
    )

    with tab1:
        _render_simulation_tab(
            lang,
            experiment,
            split,
            cache_dir,
            windows,
            points,
            chosen_runs,
            selected_models,
            data_cfg,
        )
    with tab2:
        _render_results_tab(lang, experiment, split, all_runs, data_cfg)
    with tab3:
        _render_ablations_tab(lang, split)
    with tab4:
        _render_eda_tab(lang, cache_dir, data_cfg)
    with tab5:
        _render_project_tab(lang)


if __name__ == "__main__":
    main()

"""Interactive 2D and 3D Plotly figures for the TrajAir demo app (EXECUTION_PLAN Phase 5).

Nothing here imports Streamlit, so every figure builder is pure, fast to test and
reusable in both ``demo/app.py`` and the standalone Plan B HTML export (``demo/prepare.py``).
"""

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from demo.core import (
    FIELD_ELEVATION_KM,
    RUNWAY,
    SceneData,
    icao,
    model_info,
    model_order,
    week_label,
    wind_summary,
)
from trajair_forecasting.data.windows import WindowSet

AIRSPACE_RADIUS_KM = 5.0
"""TrajAir recording cylinder radius around the airport (PROJECT_PLAN §2)."""

RUNWAY_LENGTH_KM = float(np.linalg.norm(RUNWAY[1] - RUNWAY[0]))
"""Length of KBTP Runway 08/26 in km (1.46 km)."""

_PAST_COLOR = "#334155"
_TRUE_COLOR = "#257de0"
_OTHER_COLOR = "#94a3b8"
_RUNWAY_COLOR = "#6b7280"
_PLANE_COLOR = "#111827"


def _break_gaps(frames: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """Insert NaN rows where ``frames`` jumps by more than 1 second.

    Args:
        frames: Sorted frame indices ``(N,)``.
        xyz: Coordinates ``(N, 3)``.

    Returns:
        Array ``(M, 3)`` with NaN separators so disconnected segments are not joined.
    """
    if len(frames) <= 1:
        return xyz
    gaps = np.flatnonzero(np.diff(frames) > 1)
    if len(gaps) == 0:
        return xyz
    parts = []
    start = 0
    nan_row = np.full((1, xyz.shape[1]), np.nan, dtype=float)
    for gap in gaps:
        parts.append(xyz[start : gap + 1])
        parts.append(nan_row)
        start = gap + 1
    parts.append(xyz[start:])
    return np.vstack(parts)


def _circle_xy(radius_km: float, n: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(x, y)`` points of a circle centred at the runway midpoint."""
    cx = float(RUNWAY[:, 0].mean())
    cy = float(RUNWAY[:, 1].mean())
    theta = np.linspace(0.0, 2.0 * np.pi, n)
    return cx + radius_km * np.cos(theta), cy + radius_km * np.sin(theta)


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert ``#RRGGBB`` to an ``rgba(r, g, b, alpha)`` string."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha})"


def _wind_at(scene: SceneData, aircraft_id: int, t: int) -> tuple[float, float]:
    """Return ``(wind_x, wind_y)`` at frame ``t``, falling back to the nearest point."""
    track = scene.tracks[aircraft_id]
    idx = track.at(t)
    if idx is None:
        idx = int(np.clip(np.searchsorted(track.frames, t), 0, len(track.frames) - 1))
    return float(track.wind[idx, 0]), float(track.wind[idx, 1])


def _heading_deg(track: Any, t: int) -> float:
    """Compute clockwise heading angle in degrees from +y (0=North, 90=East)."""
    idx = track.at(t)
    if idx is None:
        return 0.0
    prev = track.at(t - 1)
    if prev is not None:
        dv = track.xyz[idx, :2] - track.xyz[prev, :2]
    else:
        nxt = track.at(t + 1)
        if nxt is not None:
            dv = track.xyz[nxt, :2] - track.xyz[idx, :2]
        else:
            return 0.0
    if float(np.hypot(dv[0], dv[1])) < 1e-6:
        return 0.0
    return float(np.degrees(np.arctan2(dv[0], dv[1])))


def _runway_centered_bounds(
    scene: SceneData,
    windows: WindowSet,
    aircraft_id: int,
    pad_km: float = 0.65,
    min_half_km: float = 3.2,
) -> tuple[list[float], list[float]]:
    """Return fixed square bounds centred on the KBTP runway midpoint across the whole flight.

    Because the bounds depend only on ``(scene, aircraft_id)`` rather than frame ``t``,
    the runway stays pinned at the exact same screen position as the timeline advances.
    """
    cx = float(RUNWAY[:, 0].mean())
    cy = float(RUNWAY[:, 1].mean())
    pts = [RUNWAY]
    track = scene.tracks.get(aircraft_id)
    if track is not None and len(track.xyz):
        pts.append(track.xyz[:, :2])
    valid_times = scene.window_times(aircraft_id)
    if len(valid_times):
        win_rows = [scene.lookup[(aircraft_id, int(wt))] for wt in valid_times]
        pts.append(windows.P_true[win_rows, :, :2].reshape(-1, 2))
    stacked = np.vstack(pts)
    finite = np.isfinite(stacked).all(axis=1)
    if finite.any():
        stacked = stacked[finite]
        dx = float(np.max(np.abs(stacked[:, 0] - cx)))
        dy = float(np.max(np.abs(stacked[:, 1] - cy)))
        half = max(min_half_km, dx + pad_km, dy + pad_km)
    else:
        half = min_half_km
    return [cx - half, cx + half], [cy - half, cy + half]


def _altitude_bounds(scene: SceneData, aircraft_id: int, pad_km: float = 0.1) -> list[float]:
    """Return a fixed altitude range for the 3D view of one aircraft's flight.

    A fixed 0–1.8 km range flattens a pattern flown 300 m above the field; fitting the
    range to the flight (and the field) makes climbs and descents visible.

    Args:
        scene: Scene tracks.
        aircraft_id: Focused aircraft id.
        pad_km: Margin above and below.

    Returns:
        ``[z_min, z_max]`` in km.
    """
    track = scene.tracks.get(aircraft_id)
    low, high = FIELD_ELEVATION_KM, FIELD_ELEVATION_KM + 0.3
    if track is not None and len(track.xyz):
        z = track.xyz[:, 2][np.isfinite(track.xyz[:, 2])]
        if len(z):
            low, high = min(low, float(z.min())), max(high, float(z.max()))
    return [max(0.0, low - pad_km), high + pad_km]


def _layout_base(
    title: str,
    height: int = 480,
    *,
    show_legend: bool = True,
    legend_side: str = "top",
    legend_y: float | None = None,
    top_margin: int = 96,
    bottom_margin: int = 42,
    right_margin: int = 18,
) -> dict[str, Any]:
    """Return common clean Plotly layout defaults without overlapping legends."""
    use_right = show_legend and legend_side == "right"
    use_bottom = show_legend and legend_side == "bottom"
    layout: dict[str, Any] = {
        "title": {
            "text": title,
            "font": {"size": 14},
            "x": 0.01,
            "xanchor": "left",
            "y": 0.985,
            "yanchor": "top",
        },
        "height": height,
        "margin": {
            "l": 48,
            "r": 170 if use_right else right_margin,
            "t": 46 if (not show_legend or use_right or use_bottom) else top_margin,
            "b": bottom_margin,
        },
        "template": "plotly_white",
        "showlegend": show_legend,
        "hovermode": "closest",
    }
    if show_legend:
        if use_right:
            layout["legend"] = {
                "orientation": "v",
                "yanchor": "top",
                "y": 0.98 if legend_y is None else legend_y,
                "xanchor": "left",
                "x": 1.02,
                "font": {"size": 11},
                "itemsizing": "constant",
                "traceorder": "normal",
            }
        elif use_bottom:
            layout["legend"] = {
                "orientation": "h",
                "yanchor": "top",
                "y": -0.15 if legend_y is None else legend_y,
                "xanchor": "center",
                "x": 0.5,
                "font": {"size": 10.5},
                "itemsizing": "constant",
                "traceorder": "normal",
            }
        else:
            layout["legend"] = {
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02 if legend_y is None else legend_y,
                "xanchor": "center",
                "x": 0.5,
                "font": {"size": 10},
                "itemsizing": "constant",
            }
    return layout


def _add_wind_badge(fig: go.Figure, wind_x: float, wind_y: float) -> None:
    """Add identical wind summary badge and directional arrow in top-left paper coords."""
    info = wind_summary(wind_x, wind_y)
    speed = info["speed_mps"]
    side = info["pattern_side"]
    landing = info["landing"]
    if speed > 0.2:
        ux, uy = wind_x / speed, wind_y / speed
        px_len = 26.0
        fig.add_annotation(
            x=0.05 + 0.015 * ux,
            y=0.87 + 0.015 * uy,
            ax=-px_len * ux,
            ay=px_len * uy,
            xref="paper",
            yref="paper",
            axref="pixel",
            ayref="pixel",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.2,
            arrowwidth=2.5,
            arrowcolor="#2563eb",
        )
        side_txt = (
            f" · Land {landing} · Pattern {side}" if landing is not None else " · Calm along rwy"
        )
        fig.add_annotation(
            x=0.015,
            y=0.985,
            xref="paper",
            yref="paper",
            xanchor="left",
            yanchor="top",
            text=f"<b>Wind:</b> {speed:.1f} m/s ({info['speed_kt']:.0f} kt){side_txt}",
            showarrow=False,
            font={"size": 10.5, "color": "#1e40af"},
            bgcolor="rgba(255,255,255,0.88)",
            bordercolor="rgba(37,99,235,0.25)",
            borderwidth=1,
            borderpad=3,
        )
    else:
        fig.add_annotation(
            x=0.015,
            y=0.985,
            xref="paper",
            yref="paper",
            xanchor="left",
            yanchor="top",
            text="<b>Wind:</b> calm (0 m/s)",
            showarrow=False,
            font={"size": 10.5, "color": "#475569"},
            bgcolor="rgba(255,255,255,0.88)",
            bordercolor="rgba(100,116,139,0.25)",
            borderwidth=1,
            borderpad=3,
        )


def _add_airport_2d(fig: go.Figure, wind_x: float, wind_y: float, show_ring: bool = False) -> None:
    """Add red KBTP Runway and wind indicator in 2D."""
    if show_ring:
        rx, ry = _circle_xy(AIRSPACE_RADIUS_KM)
        fig.add_trace(
            go.Scatter(
                x=rx,
                y=ry,
                mode="lines",
                line={"color": "rgba(120, 130, 140, 0.28)", "width": 1.0, "dash": "dot"},
                name="5 km zone",
                legendrank=90,
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=RUNWAY[:, 0],
            y=RUNWAY[:, 1],
            mode="lines",
            line={"color": _RUNWAY_COLOR, "width": 8},
            name=f"Runway: {RUNWAY_LENGTH_KM:.2f} km",
            legendrank=10,
            hovertemplate=(
                f"KBTP Runway ({RUNWAY_LENGTH_KM:.2f} km)<br>"
                "x=%{x:.2f} km, y=%{y:.2f} km<extra></extra>"
            ),
        )
    )
    _add_wind_badge(fig, wind_x, wind_y)


def scene_figure_2d(
    scene: SceneData,
    windows: WindowSet,
    aircraft_id: int,
    t: int,
    predictions: dict[str, np.ndarray],
    *,
    obs_len: int = 11,
    pred_step: int = 10,
    past_trail_s: int = 180,
    show_past: bool = True,
    show_truth: bool = True,
    show_other: bool = True,
    whatif_predictions: dict[str, np.ndarray] | None = None,
    whatif_wind: tuple[float, float] | None = None,
    title: str | None = None,
    height: int = 560,
) -> go.Figure:
    """Build an interactive 2D top-view figure of a scene at frame ``t``.

    Args:
        scene: Scene tracks and window lookup.
        windows: Split windows.
        aircraft_id: Focused aircraft id.
        t: Current frame (seconds).
        predictions: ``{model: array(N, T, 3)}`` absolute predicted positions in km.
        obs_len: Observation window length in seconds.
        pred_step: Seconds between predicted points.
        past_trail_s: Seconds of past trail shown before ``t``.
        show_past: Show past trajectory trail.
        show_truth: Show true future trajectory.
        show_other: Show other aircraft present in the scene at ``t``.
        whatif_predictions: Optional ``{model: array(T, 3)}`` under modified wind.
        whatif_wind: Optional ``(wind_x, wind_y)`` to annotate on the map.
        title: Custom plot title.
        height: Figure height in pixels.

    Returns:
        Configured Plotly Figure.
    """
    wind_x, wind_y = whatif_wind if whatif_wind is not None else _wind_at(scene, aircraft_id, t)
    fig = go.Figure()
    _add_airport_2d(fig, wind_x, wind_y)

    if show_other:
        first_other = True
        for other_id in scene.present_at(t):
            if other_id == aircraft_id:
                continue
            otrack = scene.tracks[other_id]
            oidx = otrack.at(t)
            if oidx is None:
                continue
            mask = (otrack.frames >= t - 45) & (otrack.frames <= t)
            trail = _break_gaps(otrack.frames[mask], otrack.xyz[mask])
            fig.add_trace(
                go.Scatter(
                    x=trail[:, 0],
                    y=trail[:, 1],
                    mode="lines",
                    line={"color": "rgba(148, 163, 184, 0.55)", "width": 1.6},
                    name="Other traffic",
                    legendgroup="other",
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            pos = otrack.xyz[oidx]
            fig.add_trace(
                go.Scatter(
                    x=[pos[0]],
                    y=[pos[1]],
                    mode="markers+text",
                    marker={"size": 8, "color": _OTHER_COLOR, "symbol": "triangle-up"},
                    text=[icao(other_id)],
                    textposition="top center",
                    textfont={"size": 9, "color": _OTHER_COLOR},
                    name="Other traffic",
                    legendgroup="other",
                    legendrank=80,
                    showlegend=first_other,
                    hovertemplate=(
                        f"Other {icao(other_id)}<br>"
                        f"x=%{{x:.2f}} km, y=%{{y:.2f}} km, z={pos[2]:.2f} km<extra></extra>"
                    ),
                )
            )
            first_other = False

    track = scene.tracks[aircraft_id]
    bounds_pts: list[np.ndarray] = []
    if show_past:
        pmask = (track.frames >= t - past_trail_s) & (track.frames <= t)
        past_xyz = _break_gaps(track.frames[pmask], track.xyz[pmask])
        bounds_pts.append(track.xyz[pmask, :2])
        fig.add_trace(
            go.Scatter(
                x=past_xyz[:, 0],
                y=past_xyz[:, 1],
                mode="lines",
                line={"color": _PAST_COLOR, "width": 2.8},
                name="Past track",
                legendrank=20,
                hovertemplate="Past<br>x=%{x:.2f} km, y=%{y:.2f} km<extra></extra>",
            )
        )

    row = scene.lookup.get((aircraft_id, t))
    if row is not None:
        p_last = windows.p_last[row]
        p_true = windows.P_true[row]
        horizons = [f"+{j * pred_step}s" for j in range(1, len(p_true) + 1)]
        if show_truth:
            tx = np.concatenate([[p_last[0]], p_true[:, 0]])
            ty = np.concatenate([[p_last[1]], p_true[:, 1]])
            tz = np.concatenate([[p_last[2]], p_true[:, 2]])
            bounds_pts.append(np.column_stack([tx, ty]))
            fig.add_trace(
                go.Scatter(
                    x=tx,
                    y=ty,
                    mode="lines+markers",
                    line={"color": _TRUE_COLOR, "width": 2.8, "dash": "dash"},
                    marker={"size": 6, "color": _TRUE_COLOR, "symbol": "circle-open"},
                    customdata=np.column_stack([["t=0s", *horizons], tz]),
                    name="True future (120 s)",
                    legendrank=30,
                    hovertemplate=(
                        "True %{customdata[0]}<br>"
                        "x=%{x:.2f} km, y=%{y:.2f} km, z=%{customdata[1]:.2f} km<extra></extra>"
                    ),
                )
            )

        for model_name in sorted(predictions, key=model_order):
            pred = predictions[model_name][row]
            info = model_info(model_name)
            px = np.concatenate([[p_last[0]], pred[:, 0]])
            py = np.concatenate([[p_last[1]], pred[:, 1]])
            pz = np.concatenate([[p_last[2]], pred[:, 2]])
            bounds_pts.append(np.column_stack([px, py]))
            err = np.concatenate([[0.0], np.linalg.norm(pred - p_true, axis=-1) * 1000.0])
            fig.add_trace(
                go.Scatter(
                    x=px,
                    y=py,
                    mode="lines+markers",
                    line={"color": info.color, "width": 2.8, "dash": info.dash},
                    marker={"size": 6, "color": info.color, "symbol": info.symbol},
                    customdata=np.column_stack([["t=0s", *horizons], pz, err]),
                    name=info.label,
                    legendrank=40 + model_order(model_name),
                    hovertemplate=(
                        f"{info.label} %{{customdata[0]}}<br>"
                        "x=%{x:.2f} km, y=%{y:.2f} km, z=%{customdata[1]:.2f} km<br>"
                        "3D err=%{customdata[2]:.0f} m<extra></extra>"
                    ),
                )
            )

        if whatif_predictions:
            for model_name in sorted(whatif_predictions, key=model_order):
                pred = whatif_predictions[model_name]
                info = model_info(model_name)
                px = np.concatenate([[p_last[0]], pred[:, 0]])
                py = np.concatenate([[p_last[1]], pred[:, 1]])
                pz = np.concatenate([[p_last[2]], pred[:, 2]])
                bounds_pts.append(np.column_stack([px, py]))
                fig.add_trace(
                    go.Scatter(
                        x=px,
                        y=py,
                        mode="lines+markers",
                        line={"color": info.color, "width": 2.5, "dash": "dashdot"},
                        marker={"size": 7, "color": info.color, "symbol": "star"},
                        customdata=np.column_stack([["t=0s", *horizons], pz]),
                        name="Simulated wind (★)",
                        legendgroup="whatif",
                        showlegend=model_name == min(whatif_predictions, key=model_order),
                        legendrank=60 + model_order(model_name),
                        hovertemplate=(
                            f"{info.label} (sim wind) %{{customdata[0]}}<br>"
                            "x=%{x:.2f} km, y=%{y:.2f} km, z=%{customdata[1]:.2f} km<extra></extra>"
                        ),
                    )
                )

    idx = track.at(t)
    if idx is not None:
        cur = track.xyz[idx]
        bounds_pts.append(cur[:2].reshape(1, 2))
        heading = _heading_deg(track, t)
        fig.add_trace(
            go.Scatter(
                x=[cur[0]],
                y=[cur[1]],
                mode="markers",
                marker={
                    "size": 15,
                    "color": _PLANE_COLOR,
                    "symbol": "arrow-up",
                    "angle": heading,
                    "line": {"color": "#ffffff", "width": 1.5},
                },
                name=f"Our Plane: {icao(aircraft_id)}",
                legendrank=70,
                hovertemplate=(
                    f"Our Plane {icao(aircraft_id)} at t={t}s<br>"
                    f"x=%{{x:.2f}} km, y=%{{y:.2f}} km, z={cur[2]:.3f} km "
                    f"({cur[2] * 3280.84:.0f} ft)<extra></extra>"
                ),
            )
        )

    xr, yr = _runway_centered_bounds(scene, windows, aircraft_id)
    week, source, scene_num = scene.key
    fig_title = (
        title or f"KBTP Top View — {week} · scene {scene_num} · {icao(aircraft_id)} · t={t}s"
    )
    fig.update_layout(
        **_layout_base(
            fig_title, height=height, legend_side="bottom", legend_y=-0.15, bottom_margin=92
        ),
        uirevision=f"2d_{scene.key}_{aircraft_id}",
    )
    fig.update_xaxes(title_text="x along runway (km)", range=xr, zeroline=True)
    fig.update_yaxes(
        title_text="y across runway (km)",
        range=yr,
        scaleanchor="x",
        scaleratio=1,
        zeroline=True,
    )
    return fig


def scene_figure_3d(
    scene: SceneData,
    windows: WindowSet,
    aircraft_id: int,
    t: int,
    predictions: dict[str, np.ndarray],
    *,
    obs_len: int = 11,
    pred_step: int = 10,
    past_trail_s: int = 180,
    show_past: bool = True,
    show_truth: bool = True,
    show_other: bool = True,
    show_stems: bool = True,
    camera_preset: str = "isometric",
    whatif_predictions: dict[str, np.ndarray] | None = None,
    whatif_wind: tuple[float, float] | None = None,
    title: str | None = None,
    height: int = 560,
) -> go.Figure:
    """Build an interactive 3D airspace figure ``(x, y, z)`` of a scene at frame ``t``.

    Args:
        scene: Scene tracks and window lookup.
        windows: Split windows.
        aircraft_id: Focused aircraft id.
        t: Current frame (seconds).
        predictions: ``{model: array(N, T, 3)}`` absolute positions in km.
        obs_len: Observation length in seconds.
        pred_step: Seconds between predicted points.
        past_trail_s: Past trail duration in seconds.
        show_past: Show past trajectory.
        show_truth: Show true future.
        show_other: Show other aircraft present at ``t``.
        show_stems: Draw vertical drop-lines to field elevation for depth perception.
        camera_preset: ``isometric``, ``approach``, ``side`` or ``top``.
        whatif_predictions: Optional ``{model: array(T, 3)}`` under modified wind.
        whatif_wind: Optional ``(wind_x, wind_y)`` to display on the wind badge.
        title: Custom plot title.
        height: Figure height in pixels.

    Returns:
        Configured 3D Plotly Figure.
    """
    wind_x, wind_y = whatif_wind if whatif_wind is not None else _wind_at(scene, aircraft_id, t)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=RUNWAY[:, 0],
            y=RUNWAY[:, 1],
            z=[FIELD_ELEVATION_KM, FIELD_ELEVATION_KM],
            mode="lines",
            line={"color": _RUNWAY_COLOR, "width": 9},
            name=f"Runway: {RUNWAY_LENGTH_KM:.2f} km",
            legendrank=10,
            hovertemplate=(
                f"KBTP Runway ({RUNWAY_LENGTH_KM:.2f} km)<br>"
                "x=%{x:.2f} km, y=%{y:.2f} km, z=0.38 km<extra></extra>"
            ),
        )
    )
    _add_wind_badge(fig, wind_x, wind_y)

    if show_other:
        first_other = True
        for other_id in scene.present_at(t):
            if other_id == aircraft_id:
                continue
            otrack = scene.tracks[other_id]
            oidx = otrack.at(t)
            if oidx is None:
                continue
            mask = (otrack.frames >= t - 45) & (otrack.frames <= t)
            trail = _break_gaps(otrack.frames[mask], otrack.xyz[mask])
            fig.add_trace(
                go.Scatter3d(
                    x=trail[:, 0],
                    y=trail[:, 1],
                    z=trail[:, 2],
                    mode="lines",
                    line={"color": "rgba(148, 163, 184, 0.55)", "width": 2},
                    name="Other traffic",
                    legendgroup="other",
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            pos = otrack.xyz[oidx]
            fig.add_trace(
                go.Scatter3d(
                    x=[pos[0]],
                    y=[pos[1]],
                    z=[pos[2]],
                    mode="markers+text",
                    marker={"size": 4.5, "color": _OTHER_COLOR, "symbol": "diamond"},
                    text=[icao(other_id)],
                    textfont={"size": 9, "color": _OTHER_COLOR},
                    name="Other traffic",
                    legendgroup="other",
                    legendrank=80,
                    showlegend=first_other,
                    hovertemplate=(
                        f"Other {icao(other_id)}<br>"
                        "x=%{x:.2f}, y=%{y:.2f}, z=%{z:.2f} km<extra></extra>"
                    ),
                )
            )
            first_other = False

    track = scene.tracks[aircraft_id]
    bounds_pts: list[np.ndarray] = []
    if show_past:
        pmask = (track.frames >= t - past_trail_s) & (track.frames <= t)
        past_xyz = _break_gaps(track.frames[pmask], track.xyz[pmask])
        bounds_pts.append(track.xyz[pmask, :2])
        fig.add_trace(
            go.Scatter3d(
                x=past_xyz[:, 0],
                y=past_xyz[:, 1],
                z=past_xyz[:, 2],
                mode="lines",
                line={"color": _PAST_COLOR, "width": 4},
                name="Past track",
                legendrank=20,
            )
        )

    row = scene.lookup.get((aircraft_id, t))
    if row is not None:
        p_last = windows.p_last[row]
        p_true = windows.P_true[row]
        horizons = [f"+{j * pred_step}s" for j in range(1, len(p_true) + 1)]
        if show_truth:
            t_pts = np.vstack([p_last, p_true])
            bounds_pts.append(t_pts[:, :2])
            fig.add_trace(
                go.Scatter3d(
                    x=t_pts[:, 0],
                    y=t_pts[:, 1],
                    z=t_pts[:, 2],
                    mode="lines+markers",
                    line={"color": _TRUE_COLOR, "width": 4, "dash": "dash"},
                    marker={"size": 4.5, "color": _TRUE_COLOR, "symbol": "circle-open"},
                    customdata=["t=0s", *horizons],
                    name="True future (120 s)",
                    legendrank=30,
                    hovertemplate=(
                        "True %{customdata}<br>x=%{x:.2f}, y=%{y:.2f}, z=%{z:.2f} km<extra></extra>"
                    ),
                )
            )
            if show_stems:
                end = p_true[-1]
                fig.add_trace(
                    go.Scatter3d(
                        x=[end[0], end[0]],
                        y=[end[1], end[1]],
                        z=[min(FIELD_ELEVATION_KM, end[2]), end[2]],
                        mode="lines",
                        line={"color": _TRUE_COLOR, "width": 1.5, "dash": "dot"},
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )

        for model_name in sorted(predictions, key=model_order):
            pred = predictions[model_name][row]
            info = model_info(model_name)
            pts = np.vstack([p_last, pred])
            bounds_pts.append(pts[:, :2])
            err = np.concatenate([[0.0], np.linalg.norm(pred - p_true, axis=-1) * 1000.0])
            fig.add_trace(
                go.Scatter3d(
                    x=pts[:, 0],
                    y=pts[:, 1],
                    z=pts[:, 2],
                    mode="lines+markers",
                    line={"color": info.color, "width": 4, "dash": info.dash},
                    marker={"size": 4, "color": info.color},
                    customdata=np.column_stack([["t=0s", *horizons], err]),
                    name=info.label,
                    legendrank=40 + model_order(model_name),
                    hovertemplate=(
                        f"{info.label} %{{customdata[0]}}<br>"
                        "x=%{x:.2f}, y=%{y:.2f}, z=%{z:.2f} km<br>"
                        "3D err=%{customdata[1]:.0f} m<extra></extra>"
                    ),
                )
            )
            if show_stems:
                end = pred[-1]
                fig.add_trace(
                    go.Scatter3d(
                        x=[end[0], end[0]],
                        y=[end[1], end[1]],
                        z=[min(FIELD_ELEVATION_KM, end[2]), end[2]],
                        mode="lines",
                        line={"color": info.color, "width": 1.5, "dash": "dot"},
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )

        if whatif_predictions:
            for model_name in sorted(whatif_predictions, key=model_order):
                pred = whatif_predictions[model_name]
                info = model_info(model_name)
                pts = np.vstack([p_last, pred])
                bounds_pts.append(pts[:, :2])
                fig.add_trace(
                    go.Scatter3d(
                        x=pts[:, 0],
                        y=pts[:, 1],
                        z=pts[:, 2],
                        mode="lines+markers",
                        line={"color": info.color, "width": 4, "dash": "dashdot"},
                        marker={"size": 4.5, "color": info.color, "symbol": "diamond"},
                        customdata=["t=0s", *horizons],
                        hovertemplate=f"{info.label} (sim wind) %{{customdata}}<extra></extra>",
                        name="Simulated wind (★)",
                        legendgroup="whatif",
                        showlegend=model_name == min(whatif_predictions, key=model_order),
                        legendrank=60 + model_order(model_name),
                    )
                )

    idx = track.at(t)
    if idx is not None:
        cur = track.xyz[idx]
        bounds_pts.append(cur[:2].reshape(1, 2))
        fig.add_trace(
            go.Scatter3d(
                x=[cur[0]],
                y=[cur[1]],
                z=[cur[2]],
                mode="markers",
                marker={"size": 7, "color": _PLANE_COLOR, "symbol": "diamond"},
                name=f"Our Plane: {icao(aircraft_id)}",
                legendrank=70,
            )
        )
        if show_stems:
            fig.add_trace(
                go.Scatter3d(
                    x=[cur[0], cur[0]],
                    y=[cur[1], cur[1]],
                    z=[min(FIELD_ELEVATION_KM, cur[2]), cur[2]],
                    mode="lines",
                    line={"color": "#e74c3c", "width": 2, "dash": "dot"},
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

    cameras = {
        "isometric": {"eye": {"x": 1.35, "y": -1.55, "z": 0.75}},
        "approach": {"eye": {"x": 2.1, "y": -0.25, "z": 0.65}},
        "side": {"eye": {"x": 0.0, "y": -2.15, "z": 0.55}},
        "top": {"eye": {"x": 0.0, "y": -0.01, "z": 2.4}},
    }
    cam = cameras.get(camera_preset, cameras["side"])
    xr, yr = _runway_centered_bounds(scene, windows, aircraft_id)
    zr = _altitude_bounds(scene, aircraft_id)

    week, source, scene_num = scene.key
    fig_title = (
        title or f"KBTP 3D Airspace — {week} · scene {scene_num} · {icao(aircraft_id)} · t={t}s"
    )
    fig.update_layout(
        **_layout_base(
            fig_title, height=height, legend_side="bottom", legend_y=-0.04, bottom_margin=72
        ),
        scene={
            "xaxis": {"title": "x along runway (km)", "range": xr},
            "yaxis": {"title": "y across runway (km)", "range": yr},
            "zaxis": {"title": "z altitude (km)", "range": zr},
            "aspectmode": "manual",
            "aspectratio": {"x": 1.1, "y": 1.05, "z": 0.6},
            "camera": cam,
            "uirevision": f"3d_{scene.key}_{aircraft_id}",
        },
    )
    return fig


def scene_animation_2d(
    scene: SceneData,
    windows: WindowSet,
    aircraft_id: int,
    predictions: dict[str, np.ndarray],
    *,
    obs_len: int = 11,
    pred_step: int = 10,
    step_s: int = 2,
    past_trail_s: int = 180,
    initial_t: int | None = None,
    whatif_predictions: dict[str, np.ndarray] | None = None,
    whatif_wind: tuple[float, float] | None = None,
    height: int = 590,
) -> go.Figure:
    """Build a merged interactive + animated 2D Plotly figure centred on the KBTP runway.

    Uses fast dict-backed animation frames, a red timeline slider, and Play/Stop buttons
    so dragging or playing updates trajectories smoothly in the browser without moving the
    runway or triggering Python reruns.

    Args:
        scene: Scene tracks and window lookup.
        windows: Split windows.
        aircraft_id: Focused aircraft id.
        predictions: ``{model: array(N, T, 3)}`` absolute positions in km.
        obs_len: Observation window length in seconds.
        pred_step: Seconds between predicted points.
        step_s: Seconds between animation frames.
        past_trail_s: Past trail duration in seconds.
        initial_t: Optional starting timestamp ``t`` to open at.
        whatif_predictions: Optional ``{model: array(T, 3) or (N, T, 3)}`` under modified
            wind.
        whatif_wind: Optional ``(wind_x, wind_y)`` to display on the wind badge.
        height: Figure height in pixels.

    Returns:
        Animated Plotly Figure with Play/Stop buttons and red timeline slider.
    """
    track = scene.tracks[aircraft_id]
    valid_times = scene.window_times(aircraft_id)
    if len(valid_times):
        t_start, t_end = int(valid_times[0]), int(valid_times[-1])
    else:
        t_start, t_end = int(track.frames[0]), int(track.frames[-1])
    times = list(range(t_start, t_end + 1, max(1, step_s)))
    if not times or times[-1] != t_end:
        times.append(t_end)
    if initial_t is not None and t_start <= int(initial_t) <= t_end and int(initial_t) not in times:
        times = sorted([*times, int(initial_t)])
    active_idx = (
        times.index(int(initial_t)) if initial_t is not None and int(initial_t) in times else 0
    )
    active_t = times[active_idx]
    model_names = sorted(predictions, key=model_order)
    whatif_names = sorted(whatif_predictions, key=model_order) if whatif_predictions else []

    def frame_traces(t: int) -> list[dict[str, Any]]:
        """Return lightweight trace dicts for frame ``t`` in a fixed order."""
        traces: list[dict[str, Any]] = []
        # 1. Other aircraft positions at t
        ox: list[float] = []
        oy: list[float] = []
        otext: list[str] = []
        for other_id in scene.present_at(t):
            if other_id == aircraft_id:
                continue
            oidx = scene.tracks[other_id].at(t)
            if oidx is not None:
                pos = scene.tracks[other_id].xyz[oidx]
                ox.append(float(pos[0]))
                oy.append(float(pos[1]))
                otext.append(icao(other_id))
        traces.append(
            {
                "type": "scatter",
                "x": ox if ox else [None],
                "y": oy if oy else [None],
                "mode": "markers+text",
                "marker": {"size": 8, "color": _OTHER_COLOR, "symbol": "triangle-up"},
                "text": otext if otext else [""],
                "textposition": "top center",
                "textfont": {"size": 9, "color": _OTHER_COLOR},
                "name": "Other traffic",
                "legendrank": 80,
            }
        )

        # 2. Past track
        pmask = (track.frames >= t - past_trail_s) & (track.frames <= t)
        past_xyz = _break_gaps(track.frames[pmask], track.xyz[pmask])
        traces.append(
            {
                "type": "scatter",
                "x": past_xyz[:, 0].tolist(),
                "y": past_xyz[:, 1].tolist(),
                "mode": "lines",
                "line": {"color": _PAST_COLOR, "width": 2.8},
                "name": "Past track",
                "legendrank": 20,
            }
        )

        # 3. True future (120 s)
        row = scene.lookup.get((aircraft_id, t))
        if row is not None:
            p_last = windows.p_last[row]
            p_true = windows.P_true[row]
            tx = np.concatenate([[p_last[0]], p_true[:, 0]]).tolist()
            ty = np.concatenate([[p_last[1]], p_true[:, 1]]).tolist()
        else:
            tx, ty = [], []
        traces.append(
            {
                "type": "scatter",
                "x": tx,
                "y": ty,
                "mode": "lines+markers",
                "line": {"color": _TRUE_COLOR, "width": 2.8, "dash": "dash"},
                "marker": {"size": 6, "color": _TRUE_COLOR, "symbol": "circle-open"},
                "name": "True future (120 s)",
                "legendrank": 30,
            }
        )

        # 4..K. Model predictions
        for mname in model_names:
            info = model_info(mname)
            if row is not None:
                p_last = windows.p_last[row]
                pred = predictions[mname][row]
                px = np.concatenate([[p_last[0]], pred[:, 0]]).tolist()
                py = np.concatenate([[p_last[1]], pred[:, 1]]).tolist()
            else:
                px, py = [], []
            traces.append(
                {
                    "type": "scatter",
                    "x": px,
                    "y": py,
                    "mode": "lines+markers",
                    "line": {"color": info.color, "width": 2.8, "dash": info.dash},
                    "marker": {"size": 6, "color": info.color, "symbol": info.symbol},
                    "name": info.label,
                    "legendrank": 40 + model_order(mname),
                }
            )

        # Optional live wind what-if traces
        if whatif_predictions:
            for mname in whatif_names:
                info = model_info(mname)
                arr = whatif_predictions[mname]
                if arr.ndim == 3 and row is not None:
                    p_last = windows.p_last[row]
                    pred = arr[row]
                    wx_pts = np.concatenate([[p_last[0]], pred[:, 0]]).tolist()
                    wy_pts = np.concatenate([[p_last[1]], pred[:, 1]]).tolist()
                elif arr.ndim == 2 and t == active_t and row is not None:
                    p_last = windows.p_last[row]
                    wx_pts = np.concatenate([[p_last[0]], arr[:, 0]]).tolist()
                    wy_pts = np.concatenate([[p_last[1]], arr[:, 1]]).tolist()
                else:
                    wx_pts, wy_pts = [], []
                traces.append(
                    {
                        "type": "scatter",
                        "x": wx_pts,
                        "y": wy_pts,
                        "mode": "lines+markers",
                        "line": {"color": info.color, "width": 2.5, "dash": "dashdot"},
                        "marker": {"size": 7, "color": info.color, "symbol": "star"},
                        "name": "Simulated wind (★)",
                        "hovertemplate": f"{info.label} (sim wind)<extra></extra>",
                        "legendgroup": "whatif",
                        "showlegend": mname == whatif_names[0],
                        "legendrank": 60 + model_order(mname),
                    }
                )

        # K+1. Focused aircraft marker
        idx = track.at(t)
        cx = [float(track.xyz[idx, 0])] if idx is not None else []
        cy = [float(track.xyz[idx, 1])] if idx is not None else []
        heading = _heading_deg(track, t)
        traces.append(
            {
                "type": "scatter",
                "x": cx,
                "y": cy,
                "mode": "markers",
                "marker": {
                    "size": 15,
                    "color": _PLANE_COLOR,
                    "symbol": "arrow-up",
                    "angle": heading,
                    "line": {"color": "#ffffff", "width": 1.5},
                },
                "name": f"Our Plane: {icao(aircraft_id)}",
                "legendrank": 70,
            }
        )
        return traces

    base_fig = go.Figure()
    wx, wy = whatif_wind if whatif_wind is not None else _wind_at(scene, aircraft_id, active_t)
    _add_airport_2d(base_fig, wx, wy)
    base_data = list(base_fig.data)
    n_static = len(base_data)
    initial_dyn = frame_traces(active_t)
    dynamic_indices = list(range(n_static, n_static + len(initial_dyn)))

    xr, yr = _runway_centered_bounds(scene, windows, aircraft_id)
    week, source, scene_num = scene.key
    layout = _layout_base(
        f"KBTP Top View — {week} · scene {scene_num} · {icao(aircraft_id)}",
        height=height,
        legend_side="bottom",
        legend_y=-0.16,
        bottom_margin=92,
    )
    layout["margin"]["t"] = 104
    layout["uirevision"] = f"2d_{scene.key}_{aircraft_id}"
    layout["updatemenus"] = [
        {
            "type": "buttons",
            "showactive": False,
            "x": 0.0,
            "y": 1.028,
            "xanchor": "left",
            "yanchor": "bottom",
            "direction": "left",
            "bgcolor": "#ffffff",
            "bordercolor": "#cbd5e1",
            "borderwidth": 1,
            "font": {"size": 11, "color": "#0f172a"},
            "buttons": [
                {
                    "label": "▶ Play",
                    "method": "animate",
                    "args": [
                        None,
                        {
                            "frame": {"duration": 150, "redraw": False},
                            "fromcurrent": True,
                            "transition": {"duration": 0},
                        },
                    ],
                },
                {
                    "label": "⏹ Stop",
                    "method": "animate",
                    "args": [
                        [None],
                        {
                            "frame": {"duration": 0, "redraw": False},
                            "mode": "immediate",
                            "transition": {"duration": 0},
                        },
                    ],
                },
            ],
        }
    ]
    layout["sliders"] = [
        {
            "active": active_idx,
            "x": 0.28,
            "len": 0.72,
            "y": 1.02,
            "xanchor": "left",
            "yanchor": "bottom",
            "pad": {"b": 4, "t": 4},
            "bgcolor": "#e2e8f0",
            "activebgcolor": "#ff4b4b",
            "bordercolor": "#ff4b4b",
            "borderwidth": 1,
            "ticklen": 0,
            "minorticklen": 0,
            "tickcolor": "rgba(0,0,0,0)",
            "font": {"size": 1, "color": "rgba(0,0,0,0)"},
            "currentvalue": {
                "prefix": "Frame t = ",
                "suffix": " s",
                "font": {"size": 12, "color": "#dc2626"},
                "offset": 6,
            },
            "steps": [
                {
                    "args": [
                        [str(t)],
                        {
                            "frame": {"duration": 0, "redraw": False},
                            "mode": "immediate",
                            "transition": {"duration": 0},
                        },
                    ],
                    "label": f"{t}",
                    "method": "animate",
                }
                for t in times
            ],
        }
    ]

    fig = go.Figure(
        data=[*base_data, *initial_dyn],
        layout=layout,
        frames=[
            {"name": str(t), "data": frame_traces(t), "traces": dynamic_indices} for t in times
        ],
    )
    fig.layout.annotations = base_fig.layout.annotations
    fig.update_xaxes(title_text="x along runway (km)", range=xr, zeroline=True)
    fig.update_yaxes(
        title_text="y across runway (km)",
        range=yr,
        scaleanchor="x",
        scaleratio=1,
        zeroline=True,
    )
    return fig


def altitude_profile_figure(
    scene: SceneData,
    windows: WindowSet,
    aircraft_id: int,
    t: int,
    predictions: dict[str, np.ndarray],
    *,
    obs_len: int = 11,
    pred_step: int = 10,
    past_trail_s: int = 120,
    whatif_predictions: dict[str, np.ndarray] | None = None,
    height: int = 215,
    show_legend: bool = False,
) -> go.Figure:
    """Plot altitude ``z(t)`` over past, observed window, true future and model predictions.

    Args:
        scene: Scene tracks and window lookup.
        windows: Split windows.
        aircraft_id: Focused aircraft id.
        t: Current frame (seconds).
        predictions: ``{model: array(N, T, 3)}`` absolute positions in km.
        obs_len: Observation window length.
        pred_step: Seconds between predicted points.
        past_trail_s: Past seconds shown.
        whatif_predictions: Optional ``{model: array(T, 3)}`` under modified wind.
        height: Figure height in pixels.
        show_legend: Show legend above the chart.

    Returns:
        Plotly Figure of altitude vs relative time ``dt`` (seconds from ``t``).
    """
    fig = go.Figure()
    track = scene.tracks[aircraft_id]

    pmask = (track.frames >= t - past_trail_s) & (track.frames <= t)
    if pmask.any():
        pframes = track.frames[pmask] - t
        pz = track.xyz[pmask, 2]
        fig.add_trace(
            go.Scatter(
                x=pframes,
                y=pz,
                mode="lines",
                line={"color": _PAST_COLOR, "width": 2.4},
                name="Past track",
                customdata=pz * 3280.84,
                hovertemplate="t%{x:+d}s<br>z=%{y:.3f} km (%{customdata:.0f} ft)<extra></extra>",
            )
        )

    row = scene.lookup.get((aircraft_id, t))
    if row is not None:
        p_last = windows.p_last[row]
        p_true = windows.P_true[row]
        dt = [0, *[j * pred_step for j in range(1, len(p_true) + 1)]]
        tz = np.concatenate([[p_last[2]], p_true[:, 2]])
        fig.add_trace(
            go.Scatter(
                x=dt,
                y=tz,
                mode="lines+markers",
                line={"color": _TRUE_COLOR, "width": 2.6, "dash": "dash"},
                marker={"size": 5, "color": _TRUE_COLOR},
                name="True future",
                customdata=tz * 3280.84,
                hovertemplate="t+%{x}s<br>z=%{y:.3f} km (%{customdata:.0f} ft)<extra></extra>",
            )
        )
        for mname in sorted(predictions, key=model_order):
            pred = predictions[mname][row]
            info = model_info(mname)
            pz = np.concatenate([[p_last[2]], pred[:, 2]])
            fig.add_trace(
                go.Scatter(
                    x=dt,
                    y=pz,
                    mode="lines+markers",
                    line={"color": info.color, "width": 2.4, "dash": info.dash},
                    marker={"size": 5, "color": info.color, "symbol": info.symbol},
                    name=info.label,
                    customdata=pz * 3280.84,
                    hovertemplate=(
                        f"{info.label} t+%{{x}}s<br>"
                        "z=%{y:.3f} km (%{customdata:.0f} ft)<extra></extra>"
                    ),
                )
            )
        if whatif_predictions:
            for mname in sorted(whatif_predictions, key=model_order):
                pred = whatif_predictions[mname]
                info = model_info(mname)
                pz = np.concatenate([[p_last[2]], pred[:, 2]])
                fig.add_trace(
                    go.Scatter(
                        x=dt,
                        y=pz,
                        mode="lines+markers",
                        line={"color": info.color, "width": 2.2, "dash": "dashdot"},
                        marker={"size": 6, "color": info.color, "symbol": "star"},
                        name=f"{info.label} (what-if)",
                    )
                )

    fig.add_vline(x=0, line_width=1.5, line_dash="dot", line_color="#e74c3c")
    fig.add_hline(
        y=FIELD_ELEVATION_KM,
        line_width=1.0,
        line_dash="dash",
        line_color=_RUNWAY_COLOR,
        annotation_text="Field 380m",
        annotation_position="top right",
        annotation_font_size=9,
    )
    fig.update_layout(
        **_layout_base(
            "Altitude Profile (z)",
            height=height,
            show_legend=show_legend,
            top_margin=62 if show_legend else 34,
            bottom_margin=36,
        )
    )
    fig.update_xaxes(title_text="dt from t (s)", title_font={"size": 11})
    fig.update_yaxes(title_text="z (km)", title_font={"size": 11})
    return fig


def window_horizon_figure(
    truth: np.ndarray,
    window_preds: dict[str, np.ndarray],
    pred_step: int = 10,
    *,
    height: int = 205,
    show_legend: bool = False,
) -> go.Figure:
    """Plot 3D error at each horizon ``+10s … +120s`` for one single window.

    Args:
        truth: True future positions ``(T, 3)`` in km.
        window_preds: ``{model: array(T, 3)}`` in km.
        pred_step: Seconds between predicted points.
        height: Figure height in pixels.
        show_legend: Show legend above the chart.

    Returns:
        Plotly Figure of per-horizon error (m) for this frame.
    """
    fig = go.Figure()
    horizons = [j * pred_step for j in range(1, len(truth) + 1)]
    for mname in sorted(window_preds, key=model_order):
        info = model_info(mname)
        err_m = np.linalg.norm(window_preds[mname] - truth, axis=-1) * 1000.0
        fig.add_trace(
            go.Scatter(
                x=horizons,
                y=err_m,
                mode="lines+markers",
                line={"color": info.color, "width": 2.5, "dash": info.dash},
                marker={"size": 6, "color": info.color, "symbol": info.symbol},
                name=info.label,
                hovertemplate=f"{info.label} @ +%{{x}}s: %{{y:.0f}} m<extra></extra>",
            )
        )
    fig.update_layout(
        **_layout_base(
            "Window Error vs Horizon",
            height=height,
            show_legend=show_legend,
            top_margin=62 if show_legend else 34,
            bottom_margin=36,
        )
    )
    fig.update_xaxes(title_text="Horizon (s)", dtick=20, title_font={"size": 11})
    fig.update_yaxes(title_text="3D error (m)", rangemode="tozero", title_font={"size": 11})
    return fig


# --------------------------------------------------------------------------- global analysis charts


def horizon_comparison_figure(
    horizon_df: pd.DataFrame,
    *,
    unit: str = "km",
    relative_to_physics: bool = False,
) -> go.Figure:
    """Plot error by horizon across all models (mean ± 1 std across seeds).

    Args:
        horizon_df: Output of :func:`demo.core.horizon_table`.
        unit: ``km`` or ``m``.
        relative_to_physics: If True, plot % error change relative to ``constant_velocity``.

    Returns:
        Plotly Figure.
    """
    fig = go.Figure()
    if horizon_df.empty:
        return fig

    agg = horizon_df.groupby(["model", "horizon_s"])["ade"].agg(["mean", "std"]).reset_index()
    agg["std"] = agg["std"].fillna(0.0)

    baseline = agg[agg["model"] == "constant_velocity"].set_index("horizon_s")["mean"]
    scale = 1000.0 if unit == "m" else 1.0

    for mname in sorted(agg["model"].unique(), key=model_order):
        sub = agg[agg["model"] == mname].sort_values("horizon_s")
        info = model_info(mname)
        x = sub["horizon_s"].to_numpy()
        if relative_to_physics and not baseline.empty:
            ref = baseline.reindex(x).to_numpy()
            y = 100.0 * (sub["mean"].to_numpy() - ref) / ref
            ystd = 100.0 * sub["std"].to_numpy() / ref
            y_label = "ADE change vs physics (%)"
        else:
            y = sub["mean"].to_numpy() * scale
            ystd = sub["std"].to_numpy() * scale
            y_label = f"Average Displacement Error ({unit})"

        if np.any(ystd > 0):
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([x, x[::-1]]),
                    y=np.concatenate([y + ystd, (y - ystd)[::-1]]),
                    fill="toself",
                    fillcolor=_hex_to_rgba(info.color, 0.16),
                    line={"color": "rgba(0,0,0,0)"},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines+markers",
                line={"color": info.color, "width": 2.8, "dash": info.dash},
                marker={"size": 7, "color": info.color, "symbol": info.symbol},
                name=info.label,
                hovertemplate=f"{info.label} @ +%{{x}}s: %{{y:.3f}}<extra></extra>",
            )
        )

    if relative_to_physics:
        fig.add_hline(y=0.0, line_dash="dash", line_color="#7f8c8d")
    fig.update_layout(**_layout_base("Error by Prediction Horizon (10 s → 120 s)", height=440))
    fig.update_xaxes(title_text="Prediction horizon (s)", dtick=10)
    fig.update_yaxes(title_text=y_label, rangemode="normal" if relative_to_physics else "tozero")
    return fig


def _leaderboard_style(name: str) -> tuple[str, str]:
    """Return ``(label, colour)`` of a leaderboard row.

    Ladder models and the best ensemble keep their colours; the other ensembles are grey.
    """
    info = model_info(name)
    return info.label, (info.color if info.family != "other" else "#b0b0b0")


def accuracy_vs_latency_figure(leaderboard: pd.DataFrame) -> go.Figure:
    """Plot test (or validation) ADE against CPU latency per aircraft (report §7.4).

    Args:
        leaderboard: Output of :func:`demo.core.results_leaderboard`.

    Returns:
        Scatter with the 95% scene-bootstrap interval of each ADE as error bars.
    """
    fig = go.Figure()
    if leaderboard.empty:
        return fig
    rows = leaderboard.dropna(subset=["cpu_ms", "ade"])
    for _, row in rows.iterrows():
        label, color = _leaderboard_style(str(row["model"]))
        if model_info(str(row["model"])).family == "other":
            label = str(row["label"]).replace("Ensemble: ", "Ens. ")
        has_ci = "ade_low" in row and pd.notna(row.get("ade_low"))
        fig.add_trace(
            go.Scatter(
                x=[row["cpu_ms"]],
                y=[row["ade"]],
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": [row["ade_high"] - row["ade"]] if has_ci else [0],
                    "arrayminus": [row["ade"] - row["ade_low"]] if has_ci else [0],
                    "visible": bool(has_ci),
                    "color": color,
                },
                mode="markers",
                marker={
                    "size": 12,
                    "color": color,
                    "symbol": model_info(str(row["model"])).symbol,
                    "line": {"color": "#ffffff", "width": 1.5},
                },
                name=label,
                showlegend=model_info(str(row["model"])).family != "other",
                hovertemplate=(
                    f"{row['label']}<br>ADE %{{y:.3f}} km<br>CPU %{{x:.3g}} ms per aircraft"
                    "<extra></extra>"
                ),
            )
        )
    fig.update_layout(**_layout_base("Accuracy vs CPU latency (batch of 1)", height=430))
    fig.update_xaxes(title_text="CPU latency per aircraft (ms, log scale)", type="log")
    fig.update_yaxes(title_text="ADE (km), 95% interval over scenes")
    return fig


def traffic_figure(leaderboard: pd.DataFrame) -> go.Figure:
    """Plot ADE for aircraft alone vs with traffic within 2 km (report §7.5).

    Args:
        leaderboard: Output of :func:`demo.core.results_leaderboard`.

    Returns:
        Grouped bars, one group per model (ladder models and the best ensemble).
    """
    fig = go.Figure()
    if leaderboard.empty:
        return fig
    rows = leaderboard[[model_info(str(m)).family != "other" for m in leaderboard["model"]]]
    labels = [model_info(str(m)).label for m in rows["model"]]
    for column, name, color in (
        ("ade_alone", "Alone", "#94a3b8"),
        ("ade_with_traffic", "With traffic (< 2 km)", "#334155"),
    ):
        fig.add_trace(
            go.Bar(
                x=labels,
                y=rows[column],
                name=name,
                marker_color=color,
                hovertemplate=f"%{{x}} ({name}): %{{y:.3f}} km<extra></extra>",
            )
        )
    fig.update_layout(**_layout_base("Alone vs with traffic", height=380), barmode="group")
    fig.update_yaxes(title_text="ADE (km)", rangemode="tozero")
    return fig


def grouped_breakdown_figure(
    grouped_df: pd.DataFrame,
    metric: str = "ade",
    title: str = "Grouped Performance",
) -> go.Figure:
    """Build a grouped bar chart with mean ± std error bars per model and group.

    Args:
        grouped_df: Output of :func:`demo.core.grouped_table`.
        metric: ``ade`` or ``fde``.
        title: Chart title.

    Returns:
        Plotly Figure.
    """
    fig = go.Figure()
    if grouped_df.empty:
        return fig

    agg = grouped_df.groupby(["model", "group"])[metric].agg(["mean", "std"]).reset_index()
    agg["std"] = agg["std"].fillna(0.0)
    groups = sorted(agg["group"].unique())
    display_groups = [week_label(str(g)) for g in groups]

    for mname in sorted(agg["model"].unique(), key=model_order):
        sub = agg[agg["model"] == mname].set_index("group").reindex(groups)
        info = model_info(mname)
        errs = sub["std"].to_numpy()
        fig.add_trace(
            go.Bar(
                x=display_groups,
                y=sub["mean"].to_numpy(),
                error_y={"type": "data", "array": errs, "visible": bool(np.any(errs > 0))},
                marker_color=info.color,
                name=info.label,
                hovertemplate=f"{info.label} (%{{x}}): %{{y:.3f}} km<extra></extra>",
            )
        )

    fig.update_layout(**_layout_base(title, height=400), barmode="group")
    fig.update_yaxes(title_text=f"{metric.upper()} (km)", rangemode="tozero")
    return fig


def training_curves_figure(history_df: pd.DataFrame, metric: str = "val_ade") -> go.Figure:
    """Plot training history curves across epochs for deep models.

    Args:
        history_df: Output of :func:`demo.core.history_table`.
        metric: Metric column to plot (e.g. ``val_ade``, ``val_loss``, ``train_loss``, ``lr``).

    Returns:
        Plotly Figure.
    """
    fig = go.Figure()
    if history_df.empty or metric not in history_df.columns:
        return fig

    for (mname, seed), sub in history_df.groupby(["model", "seed"]):
        info = model_info(str(mname))
        sub = sub.sort_values("epoch")
        fig.add_trace(
            go.Scatter(
                x=sub["epoch"],
                y=sub[metric],
                mode="lines",
                line={"color": info.color, "width": 2, "dash": info.dash},
                name=f"{info.label} (seed {seed})",
                hovertemplate=f"{info.label} s{seed} ep %{{x}}: %{{y:.4f}}<extra></extra>",
            )
        )

    fig.update_layout(**_layout_base(f"Training Curves — {metric}", height=400))
    fig.update_xaxes(title_text="Epoch")
    fig.update_yaxes(title_text=metric)
    return fig


def eda_traffic_map_figure(
    points_df: pd.DataFrame,
    *,
    wind_filter: str = "all",
    speed_filter: str = "airborne",
    view_3d: bool = False,
    max_plot: int = 25_000,
) -> go.Figure:
    """Interactive KBTP traffic map showing left-hand patterns and wind direction effect.

    Args:
        points_df: Output of :func:`demo.core.airborne_points`.
        wind_filter: ``all``, ``wind_pos`` (``wind_x > 1``), ``wind_neg`` (``wind_x < -1``),
            or ``calm`` (``|wind_x| <= 1``).
        speed_filter: ``airborne`` (``>= 11 m/s``), ``ground`` (``< 11 m/s``), or ``all``.
        view_3d: Return a 3D airspace scatter instead of a 2D map.
        max_plot: Max points plotted to keep browser rendering instant.

    Returns:
        Plotly Figure.
    """
    df = points_df
    if wind_filter == "wind_pos":
        df = df[df["wind_x"] > 1.0]
    elif wind_filter == "wind_neg":
        df = df[df["wind_x"] < -1.0]
    elif wind_filter == "calm":
        df = df[df["wind_x"].abs() <= 1.0]

    if speed_filter == "airborne":
        df = df[df["speed_mps"] >= 11.0]
    elif speed_filter == "ground":
        df = df[df["speed_mps"] < 11.0]

    if len(df) > max_plot:
        df = df.sample(max_plot, random_state=0)

    fig = go.Figure()
    if view_3d:
        fig.add_trace(
            go.Scatter3d(
                x=df["x"],
                y=df["y"],
                z=df["z"],
                mode="markers",
                marker={
                    "size": 2.2,
                    "color": df["z"],
                    "colorscale": "Viridis",
                    "opacity": 0.45,
                    "colorbar": {"title": "z (km)"},
                },
                name="Traffic points",
                hovertemplate="x=%{x:.2f}, y=%{y:.2f}, z=%{z:.2f} km<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=RUNWAY[:, 0],
                y=RUNWAY[:, 1],
                z=[FIELD_ELEVATION_KM, FIELD_ELEVATION_KM],
                mode="lines",
                line={"color": _RUNWAY_COLOR, "width": 8},
                name=f"Runway: {RUNWAY_LENGTH_KM:.2f} km",
            )
        )
        fig.update_layout(
            **_layout_base(f"KBTP 3D Traffic Distribution ({len(df):,} pts)", height=560),
            scene={
                "xaxis": {"title": "x (km)", "range": [-5.2, 5.8]},
                "yaxis": {"title": "y (km)", "range": [-5.2, 5.2]},
                "zaxis": {"title": "z (km)", "range": [0.0, 1.8]},
                "aspectmode": "manual",
                "aspectratio": {"x": 1.1, "y": 1.05, "z": 0.45},
            },
        )
        return fig

    fig.add_trace(
        go.Scattergl(
            x=df["x"],
            y=df["y"],
            mode="markers",
            marker={
                "size": 2.5,
                "color": df["speed_mps"],
                "colorscale": "Turbo",
                "cmin": 0,
                "cmax": 70,
                "opacity": 0.35,
                "colorbar": {"title": "Speed (m/s)"},
            },
            name=f"Points ({len(df):,})",
            hovertemplate=(
                "x=%{x:.2f} km, y=%{y:.2f} km<br>speed=%{marker.color:.1f} m/s<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=RUNWAY[:, 0],
            y=RUNWAY[:, 1],
            mode="lines",
            line={"color": _RUNWAY_COLOR, "width": 6},
            name=f"Runway: {RUNWAY_LENGTH_KM:.2f} km",
        )
    )
    fig.update_layout(
        **_layout_base(f"KBTP Traffic Pattern Map ({len(df):,} sampled points)", height=540)
    )
    fig.update_xaxes(title_text="x along runway (km)", range=[-5.2, 5.8])
    fig.update_yaxes(
        title_text="y across runway (km)", range=[-5.2, 5.2], scaleanchor="x", scaleratio=1
    )
    return fig

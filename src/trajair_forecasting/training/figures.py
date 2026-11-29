"""Per-epoch figure of the fixed validation windows (EXECUTION_PLAN step 2.1).

Every few epochs the trainer draws the four validation windows chosen by rule in step 1.3
(straight, turning, climbing, descending), in top view: observed positions, true future,
predicted future and the runway, so that one can watch a network learn to turn.
"""

import numpy as np
from matplotlib.figure import Figure

from trajair_forecasting.data.windows import WindowSet

RUNWAY_KM: tuple[tuple[float, float], tuple[float, float]] = ((0.0, 0.0), (1.46, 0.0))
"""Runway 08/26 in the local frame (km), from EDA-2 (published length 4,801 ft)."""


def _observed_xy(
    windows: WindowSet, row: int, feature_names: list[str] | None
) -> np.ndarray | None:
    """Return the observed horizontal positions of a window, if they are among the inputs.

    Args:
        windows: The window set.
        row: Row of the window.
        feature_names: Names of the input features.

    Returns:
        ``(obs_len, 2)`` positions, or ``None`` when ``x`` / ``y`` are not input features.
    """
    if feature_names and "x" in feature_names and "y" in feature_names:
        return windows.X[row][:, [feature_names.index("x"), feature_names.index("y")]]
    return None


def plot_prediction_windows(
    windows: WindowSet,
    rows: list[tuple[str, int]],
    offsets: np.ndarray,
    epoch: int,
    feature_names: list[str] | None = None,
) -> Figure:
    """Draw the fixed validation windows with the current predictions.

    Args:
        windows: Validation windows.
        rows: ``(kind, row)`` pairs of the windows to draw.
        offsets: Predicted offsets of every validation window ``(N, T, 3)``, km.
        epoch: Epoch number, shown in the title.
        feature_names: Input feature names (to draw the observed positions).

    Returns:
        A matplotlib figure with one top-view panel per window.
    """
    fig = Figure(figsize=(3.2 * len(rows), 3.4))
    for i, (kind, row) in enumerate(rows, start=1):
        ax = fig.add_subplot(1, len(rows), i)
        p_last = windows.p_last[row]
        true = windows.P_true[row]
        predicted = p_last + offsets[row]
        observed = _observed_xy(windows, row, feature_names)
        (x0, y0), (x1, y1) = RUNWAY_KM
        ax.plot([x0, x1], [y0, y1], color="#c44e52", lw=3, label="runway")
        if observed is not None:
            ax.plot(observed[:, 0], observed[:, 1], "k.-", ms=3, lw=1, label="observed")
        ax.plot(
            [p_last[0], *true[:, 0]],
            [p_last[1], *true[:, 1]],
            "o--",
            color="#4c72b0",
            ms=3,
            label="true",
        )
        ax.plot(
            [p_last[0], *predicted[:, 0]],
            [p_last[1], *predicted[:, 1]],
            "o-",
            color="#dd8452",
            ms=3,
            label="predicted",
        )
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(kind, fontsize=9)
        ax.tick_params(labelsize=7)
        if i == 1:
            ax.legend(fontsize=6, loc="best")
    fig.suptitle(f"Fixed validation windows, epoch {epoch} (km, top view)", fontsize=10)
    fig.tight_layout()
    return fig

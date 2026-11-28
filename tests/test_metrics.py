"""Tests of the accuracy metrics (EXECUTION_PLAN step 0.7)."""

import numpy as np
import pandas as pd
import pytest

from trajair_forecasting.evaluation.metrics import (
    ade,
    ade_by_horizon,
    ade_horizontal,
    err_vertical,
    fde,
    grouped_metrics,
    overall_metrics,
    positions_from_table,
)
from trajair_forecasting.registry.run import prediction_columns


def random_positions(n: int = 50, seed: int = 0) -> np.ndarray:
    """Draw random positions of shape ``(n, 12, 3)`` in km.

    Args:
        n: Number of windows.
        seed: Seed of the generator.

    Returns:
        Float32 positions.
    """
    return np.random.default_rng(seed).normal(scale=2.0, size=(n, 12, 3)).astype(np.float32)


def as_table(ids: list[str], positions: np.ndarray) -> pd.DataFrame:
    """Write positions in the predictions layout.

    Args:
        ids: Window ids.
        positions: Positions of shape ``(N, 12, 3)``.

    Returns:
        ``window_id`` followed by ``x01, y01, z01, ..., x12, y12, z12``.
    """
    table = pd.DataFrame(positions.reshape(len(ids), -1), columns=prediction_columns(12))
    table.insert(0, "window_id", ids)
    return table


def test_constant_offset_of_3_4_0_metres_gives_5_metres() -> None:
    """A constant (3, 4, 0) m offset gives ADE = FDE = 0.005 km (plan example)."""
    true = random_positions()
    pred = true + np.array([0.003, 0.004, 0.0], dtype=np.float32)

    assert ade(pred, true) == pytest.approx(0.005, abs=1e-6)
    assert fde(pred, true) == pytest.approx(0.005, abs=1e-6)
    assert ade_horizontal(pred, true) == pytest.approx(0.005, abs=1e-6)
    assert err_vertical(pred, true) == pytest.approx(0.0, abs=1e-6)


def test_perfect_prediction_gives_zero() -> None:
    """Every metric is exactly 0 for a perfect prediction."""
    true = random_positions()

    assert overall_metrics(true, true) == {"ade": 0.0, "fde": 0.0, "ade_horiz": 0.0, "err_z": 0.0}
    assert ade_by_horizon(true, true) == [0.0] * 12


def test_horizon_values_average_to_the_ade() -> None:
    """The mean of the 12 per-horizon values equals the ADE."""
    pred, true = random_positions(seed=1), random_positions(seed=2)

    by_horizon = ade_by_horizon(pred, true)

    assert len(by_horizon) == 12
    assert np.mean(by_horizon) == pytest.approx(ade(pred, true), rel=1e-12)


def test_hand_computed_errors() -> None:
    """Two windows with known errors: FDE uses only the last point, z is separated."""
    true = np.zeros((2, 12, 3))
    pred = np.zeros((2, 12, 3))
    pred[0, -1] = [0.0, 0.0, 0.012]  # window 0: 12 m too high at 120 s only
    pred[1, :] = [0.006, 0.008, 0.0]  # window 1: 10 m horizontal error at every point

    assert fde(pred, true) == pytest.approx((0.012 + 0.010) / 2)
    assert ade(pred, true) == pytest.approx((0.012 / 12 + 0.010) / 2)
    assert ade_horizontal(pred, true) == pytest.approx(0.010 / 2)
    assert err_vertical(pred, true) == pytest.approx(0.012 / 24)
    assert ade_by_horizon(pred, true)[0] == pytest.approx(0.005)
    assert ade_by_horizon(pred, true)[-1] == pytest.approx(0.011)


def test_float32_inputs_are_accumulated_in_float64() -> None:
    """Float32 inputs give the same value as a float64 computation."""
    pred, true = random_positions(n=20_000, seed=3), random_positions(n=20_000, seed=4)
    reference = np.linalg.norm(pred.astype(np.float64) - true.astype(np.float64), axis=-1).mean()

    assert ade(pred, true) == pytest.approx(reference, rel=1e-12)


@pytest.mark.parametrize(
    ("pred_shape", "true_shape"),
    [((4, 12, 3), (4, 12, 2)), ((4, 12, 3), (5, 12, 3)), ((12, 3), (12, 3)), ((0, 12, 3),) * 2],
)
def test_invalid_shapes_raise(pred_shape: tuple[int, ...], true_shape: tuple[int, ...]) -> None:
    """Mismatched, non-3D or empty arrays raise instead of broadcasting silently."""
    with pytest.raises(ValueError):
        ade(np.zeros(pred_shape), np.zeros(true_shape))


def test_positions_from_table_round_trip() -> None:
    """The predictions layout converts back to the original (N, 12, 3) array."""
    positions = random_positions(n=3)

    ids, restored = positions_from_table(as_table(["a", "b", "c"], positions))

    assert ids.tolist() == ["a", "b", "c"]
    np.testing.assert_array_equal(restored, positions)
    with pytest.raises(ValueError, match="columns"):
        positions_from_table(as_table(["a", "b", "c"], positions).iloc[:, :-1])


def grouped_fixture() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build four windows with known errors, two weeks and both traffic situations.

    Window errors (constant over the 12 points): w1 1 km, w2 3 km (7days1, alone);
    w3 2 km (7days2, with traffic), w4 4 km (7days2, alone). The targets are stored in a
    different row order than the predictions, and the metadata has an extra window.

    Returns:
        Predictions, targets and window metadata.
    """
    ids = ["w1", "w2", "w3", "w4"]
    true = random_positions(n=4, seed=5)
    pred = true.copy()
    pred[:, :, 0] += np.array([1.0, 3.0, 2.0, 4.0], dtype=np.float32)[:, None]
    df_pred = as_table(ids, pred)
    df_true = as_table(ids, true).iloc[[2, 0, 3, 1]].reset_index(drop=True)
    meta = pd.DataFrame(
        {
            "window_id": ["w4", "w3", "w2", "w1", "w5"],
            "week": ["7days2", "7days2", "7days1", "7days1", "7days3"],
            "with_traffic": [False, True, False, False, True],
        }
    )
    return df_pred, df_true, meta


def test_grouped_metrics_by_week_aligns_by_window_id() -> None:
    """Per-week ADE / FDE / n are right even when the row orders differ."""
    df_pred, df_true, meta = grouped_fixture()

    result = grouped_metrics(df_pred, df_true, meta, by="week")

    assert list(result) == ["7days1", "7days2"]
    assert result["7days1"] == pytest.approx({"ade": 2.0, "fde": 2.0, "n": 2}, abs=1e-5)
    assert result["7days2"] == pytest.approx({"ade": 3.0, "fde": 3.0, "n": 2}, abs=1e-5)


def test_grouped_metrics_by_traffic() -> None:
    """Traffic groups are named alone / with_traffic, in that order."""
    df_pred, df_true, meta = grouped_fixture()

    result = grouped_metrics(df_pred, df_true, meta, by="traffic")

    assert list(result) == ["alone", "with_traffic"]
    assert result["alone"] == pytest.approx({"ade": 8.0 / 3, "fde": 8.0 / 3, "n": 3}, abs=1e-5)
    assert result["with_traffic"] == pytest.approx({"ade": 2.0, "fde": 2.0, "n": 1}, abs=1e-5)


def test_grouped_metrics_rejects_mismatched_windows() -> None:
    """Predictions and targets must cover exactly the same windows."""
    df_pred, df_true, meta = grouped_fixture()

    with pytest.raises(ValueError, match="different windows"):
        grouped_metrics(df_pred.iloc[:3], df_true, meta, by="week")


def test_grouped_metrics_rejects_missing_metadata() -> None:
    """Every predicted window needs a metadata row and a grouping value."""
    df_pred, df_true, meta = grouped_fixture()

    with pytest.raises(ValueError, match="no 'week' value"):
        grouped_metrics(df_pred, df_true, meta[meta["window_id"] != "w1"], by="week")
    missing_flag = meta.astype({"with_traffic": object})
    missing_flag.loc[missing_flag["window_id"] == "w2", "with_traffic"] = None
    with pytest.raises(ValueError, match="with_traffic"):
        grouped_metrics(df_pred, df_true, missing_flag, by="traffic")


def test_grouped_metrics_rejects_unknown_grouping() -> None:
    """Only the week and traffic groupings exist."""
    df_pred, df_true, meta = grouped_fixture()

    with pytest.raises(ValueError, match="by must be one of"):
        grouped_metrics(df_pred, df_true, meta, by="scene")

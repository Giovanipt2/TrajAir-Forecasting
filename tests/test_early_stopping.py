"""Tests of early stopping (EXECUTION_PLAN step 0.6)."""

import math

import pytest

from trajair_forecasting.training.early_stopping import EarlyStopping


def test_stops_after_patience_epochs_without_improvement() -> None:
    """The counter resets on improvement and stopping happens after ``patience`` bad epochs."""
    stopper = EarlyStopping(patience=2)

    results = [stopper.step(value, epoch) for epoch, value in enumerate([3, 2, 2.5, 1, 1, 1], 1)]

    assert results == [True, True, False, True, False, False]
    assert (stopper.best_value, stopper.best_epoch) == (1.0, 4)
    assert stopper.should_stop


def test_equal_value_is_not_an_improvement() -> None:
    """Only a strictly better value counts as an improvement."""
    stopper = EarlyStopping(patience=5)
    stopper.step(1.0, 1)

    assert stopper.step(1.0, 2) is False
    assert stopper.counter == 1


def test_nan_never_improves() -> None:
    """A NaN validation value is treated as no improvement."""
    stopper = EarlyStopping(patience=1)

    assert stopper.step(math.nan, 1) is False
    assert stopper.best_epoch is None
    assert stopper.should_stop


def test_max_mode() -> None:
    """In ``max`` mode a higher value is better."""
    stopper = EarlyStopping(patience=3, mode="max")

    assert [stopper.step(v, e) for e, v in enumerate([0.1, 0.3, 0.2], 1)] == [True, True, False]
    assert stopper.best_epoch == 2


def test_state_dict_round_trip() -> None:
    """A restored tracker continues exactly like the original."""
    original = EarlyStopping(patience=3)
    for epoch, value in enumerate([2.0, 1.0, 1.5], 1):
        original.step(value, epoch)

    restored = EarlyStopping(patience=3)
    restored.load_state_dict(original.state_dict())

    assert restored.state_dict() == original.state_dict()
    assert restored.step(1.2, 4) == original.step(1.2, 4)
    assert restored.counter == original.counter == 2


@pytest.mark.parametrize(("patience", "mode"), [(0, "min"), (3, "lowest")])
def test_invalid_arguments_raise(patience: int, mode: str) -> None:
    """Patience must be positive and mode must be known."""
    with pytest.raises(ValueError):
        EarlyStopping(patience=patience, mode=mode)


def test_loading_a_state_with_another_mode_raises() -> None:
    """A min-mode state cannot be loaded into a max-mode tracker."""
    with pytest.raises(ValueError, match="mode"):
        EarlyStopping(patience=3, mode="max").load_state_dict(EarlyStopping(3).state_dict())

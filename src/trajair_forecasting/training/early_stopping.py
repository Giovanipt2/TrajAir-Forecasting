"""Early stopping on a validation metric (EXECUTION_PLAN §1 and step 0.6).

Training stops when the monitored metric (validation ADE, in km) has not improved for
``patience`` consecutive epochs. The state is saved in ``last.pt`` so that a resumed run
keeps counting from where it stopped.
"""

import math
from typing import Any

MODES: tuple[str, ...] = ("min", "max")
"""Whether a lower (``min``) or a higher (``max``) value is better."""


class EarlyStopping:
    """Track the best value of a metric and tell when to stop.

    Attributes:
        patience: Number of epochs without improvement that stops training.
        mode: ``"min"`` (lower is better) or ``"max"``.
        best_value: Best value seen so far (``inf`` / ``-inf`` before the first step).
        best_epoch: Epoch of the best value (``None`` before the first improvement).
        counter: Consecutive epochs without improvement since the best one.
    """

    def __init__(self, patience: int, mode: str = "min") -> None:
        """Create an early-stopping tracker.

        Args:
            patience: Epochs without improvement before stopping; at least 1.
            mode: ``"min"`` or ``"max"``.

        Raises:
            ValueError: If ``patience`` is below 1 or ``mode`` is unknown.
        """
        if patience < 1:
            raise ValueError(f"patience must be at least 1, got {patience}")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {list(MODES)}, got '{mode}'")
        self.patience = patience
        self.mode = mode
        self.best_value = math.inf if mode == "min" else -math.inf
        self.best_epoch: int | None = None
        self.counter = 0

    def step(self, value: float, epoch: int) -> bool:
        """Record the metric of one epoch.

        A value improves only if it is strictly better than the best one; ``NaN`` never
        improves.

        Args:
            value: Metric value of the epoch.
            epoch: Epoch number.

        Returns:
            True if this epoch is the new best (save ``best.pt``), False otherwise.
        """
        improved = value < self.best_value if self.mode == "min" else value > self.best_value
        if improved:
            self.best_value = float(value)
            self.best_epoch = epoch
            self.counter = 0
        else:
            self.counter += 1
        return improved

    @property
    def should_stop(self) -> bool:
        """Whether ``patience`` epochs have passed without improvement."""
        return self.counter >= self.patience

    def state_dict(self) -> dict[str, Any]:
        """Return the state to save in ``last.pt``.

        Returns:
            The patience, mode, best value, best epoch and counter.
        """
        return {
            "patience": self.patience,
            "mode": self.mode,
            "best_value": self.best_value,
            "best_epoch": self.best_epoch,
            "counter": self.counter,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore a state returned by :meth:`state_dict`.

        Args:
            state: Saved state.

        Raises:
            ValueError: If the saved mode differs from this tracker's mode.
        """
        if state["mode"] != self.mode:
            raise ValueError(f"saved mode '{state['mode']}' differs from '{self.mode}'")
        self.patience = state["patience"]
        self.best_value = state["best_value"]
        self.best_epoch = state["best_epoch"]
        self.counter = state["counter"]

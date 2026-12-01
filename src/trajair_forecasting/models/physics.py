"""Constant velocity: the physics baseline (EXECUTION_PLAN step 1.4).

The aircraft keeps flying at its recent velocity: the mean of its last ``k`` one-second
displacements, extrapolated to every predicted point. ``k = 1`` is the parameter-free
baseline published for TrajAir; ``k`` in {1, 2, 3, 5} is chosen on validation by
``trajair tune --model constant_velocity``.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np

from trajair_forecasting.data.windows import WindowSet
from trajair_forecasting.models.base import Forecaster, ModelContext
from trajair_forecasting.utils.io import atomic_write_json

DISPLACEMENT_FEATURES: list[str] = ["dx", "dy", "dz"]
"""Input features holding the displacement since the previous second (km)."""


class ConstantVelocity(Forecaster):
    """Extrapolate the mean of the last ``k`` displacements; nothing is learned."""

    family = "physics"

    def __init__(self, params: dict[str, Any], context: ModelContext) -> None:
        """Create the model.

        Args:
            params: ``{"k": number of last displacements averaged}``.
            context: Data context; the inputs must include ``dx``, ``dy`` and ``dz``.

        Raises:
            ValueError: If ``k`` is not a positive integer or the displacement features are
                missing.
        """
        super().__init__(params, context)
        self.k = self._check_k(params.get("k"))
        self._columns = context.feature_index(DISPLACEMENT_FEATURES)

    @staticmethod
    def _check_k(k: Any) -> int:
        """Validate ``k``.

        Args:
            k: Candidate value.

        Returns:
            ``k`` as an int.

        Raises:
            ValueError: If ``k`` is not a positive integer.
        """
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"constant_velocity needs a positive integer k, got {k!r}")
        return k

    def fit(self, train: WindowSet, val: WindowSet, record: Any | None = None) -> None:
        """Do nothing: constant velocity has no learned parameter.

        Args:
            train: Training windows (unused).
            val: Validation windows (unused).
            record: Run record (unused).
        """

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Extrapolate the mean of the last ``k`` displacements.

        Args:
            X: Raw input windows ``(N, obs_len, F)``.

        Returns:
            Offsets ``(N, T, 3)`` in km: ``j * pred_step * velocity`` for ``j = 1 … T``.

        Raises:
            ValueError: If ``k`` exceeds the number of observed steps.
        """
        if self.k > X.shape[1]:
            raise ValueError(f"k = {self.k} exceeds the {X.shape[1]} observed steps")
        velocity = X[:, -self.k :, self._columns].astype(np.float64).mean(axis=1)
        seconds = self.context.pred_step * np.arange(1, self.context.n_points + 1)
        return (seconds[None, :, None] * velocity[:, None, :]).astype(np.float32)

    def flops_per_sample(self) -> tuple[int | None, str]:
        """Count the operations of one prediction analytically.

        The mean of the last ``k`` displacements costs ``k`` operations per coordinate
        (``k - 1`` additions and one division); each of the ``T`` predicted points is one
        multiplication per coordinate.

        Returns:
            ``(3 k + 3 T, "analytical")``, 45 for ``k = 3`` and ``T = 12``.
        """
        return 3 * self.k + 3 * self.context.n_points, "analytical"

    def save(self, run_dir: Path) -> None:
        """Write ``model.json`` with ``k``.

        Args:
            run_dir: Run folder.
        """
        atomic_write_json(Path(run_dir) / "model.json", {"k": self.k})

    def load(self, run_dir: Path) -> None:
        """Read ``k`` from ``model.json``.

        Args:
            run_dir: Run folder.
        """
        state = json.loads((Path(run_dir) / "model.json").read_text(encoding="utf-8"))
        self.k = self._check_k(state["k"])

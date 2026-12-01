"""The common interface of every model (EXECUTION_PLAN step 1.4, §4.1).

Every model of the ladder — physics, classical and networks — is a :class:`Forecaster`:

- ``fit(train, val, record)`` learns from the training windows (validation windows may be
  used for early stopping; ``record`` is the run's
  :class:`~trajair_forecasting.registry.run.RunRecord`, or ``None`` inside a tuning trial);
- ``predict(X)`` returns **offsets** from the last observed position, shape ``(N, T, 3)``,
  in km, float32 (absolute positions are ``p_last + offsets``);
- ``save(run_dir)`` / ``load(run_dir)`` store and restore the fitted state.

Inputs ``X`` are the raw (unscaled) windows of the cache. Models that need standardised
inputs call :meth:`ModelContext.standardise`, which applies the training statistics of the
cache's ``scaler.json``; targets are never standardised (EXECUTION_PLAN Appendix D).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from trajair_forecasting.config import DataConfig
from trajair_forecasting.data.cache import load_json
from trajair_forecasting.data.windows import WindowSet, n_target_points


@dataclass(frozen=True)
class ModelContext:
    """What a model needs to know about its data, besides the windows.

    Attributes:
        feature_names: Names of the input features (last axis of ``X``).
        x_mean: Training mean of each input feature, shape ``(F,)``.
        x_std: Training standard deviation of each input feature, shape ``(F,)``.
        n_points: Number of predicted points ``T`` (12).
        pred_step: Seconds between two predicted points (10).
        obs_len: Number of observed input steps (11).
        figure_windows: Ids of the four fixed validation windows of the per-epoch figures,
            by kind (``straight``, ``turning``, ``climbing``, ``descending``).
    """

    feature_names: list[str]
    x_mean: np.ndarray
    x_std: np.ndarray
    n_points: int
    pred_step: int
    obs_len: int
    figure_windows: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_cache(cls, cache_dir: Path, config: DataConfig) -> "ModelContext":
        """Build the context of a cache folder.

        Args:
            cache_dir: Cache folder (holds ``scaler.json``).
            config: Data configuration the cache was built from.

        Returns:
            The model context.
        """
        scaler = load_json(cache_dir, "scaler")
        return cls(
            feature_names=list(scaler["features"]),
            x_mean=np.asarray(scaler["x_mean"], dtype=np.float32),
            x_std=np.asarray(scaler["x_std"], dtype=np.float32),
            n_points=n_target_points(config),
            pred_step=config.pred_step,
            obs_len=config.obs_len,
            figure_windows=load_json(cache_dir, "figure_windows"),
        )

    def standardise(self, X: np.ndarray) -> np.ndarray:
        """Standardise input windows with the training statistics.

        Args:
            X: Raw inputs ``(N, obs_len, F)``.

        Returns:
            ``(X - mean) / std`` per feature, float32.
        """
        return ((X - self.x_mean) / self.x_std).astype(np.float32)

    def feature_index(self, names: list[str]) -> list[int]:
        """Return the positions of some input features.

        Args:
            names: Feature names.

        Returns:
            Their indices on the last axis of ``X``.

        Raises:
            ValueError: If a feature is not part of the inputs.
        """
        missing = [name for name in names if name not in self.feature_names]
        if missing:
            raise ValueError(f"input features {missing} are not available: {self.feature_names}")
        return [self.feature_names.index(name) for name in names]


class Forecaster(ABC):
    """Base class of every model; see the module docstring for the contract.

    Attributes:
        family: ``physics``, ``classical`` or ``deep`` (class attribute).
        params: Model hyperparameters (``configs/models/<model>.yaml``, ``params``).
        context: Data context (feature names, input scaler, horizon).
    """

    family: ClassVar[str]

    def __init__(self, params: dict[str, Any], context: ModelContext) -> None:
        """Create an unfitted model.

        Args:
            params: Model hyperparameters.
            context: Data context.
        """
        self.params = dict(params)
        self.context = context

    @abstractmethod
    def fit(self, train: WindowSet, val: WindowSet, record: Any | None = None) -> None:
        """Learn from the training windows.

        Args:
            train: Training windows.
            val: Validation windows (early stopping, monitoring); never used to fit weights.
            record: The run's ``RunRecord`` for logging, or ``None`` (tuning trials).
        """

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict offsets from the last observed position.

        Args:
            X: Raw input windows ``(N, obs_len, F)``.

        Returns:
            Offsets ``(N, T, 3)`` in km, float32.
        """

    @abstractmethod
    def save(self, run_dir: Path) -> None:
        """Store the fitted state in the run folder.

        Args:
            run_dir: Run folder.
        """

    @abstractmethod
    def load(self, run_dir: Path) -> None:
        """Restore the fitted state from the run folder.

        Args:
            run_dir: Run folder.
        """

    def n_params(self) -> int:
        """Return the number of learned parameters (0 for models that learn nothing)."""
        return 0

    def flops_per_sample(self) -> tuple[int | None, str]:
        """Count the floating-point operations of one prediction.

        The default is for models whose cost is not a fixed operation count (k-NN searches
        the training set, LightGBM walks trees): they are compared by measured latency
        instead (EXECUTION_PLAN 3.2).

        Returns:
            ``(flops, method)``; here ``(None, "not_applicable")``.
        """
        return None, "not_applicable"

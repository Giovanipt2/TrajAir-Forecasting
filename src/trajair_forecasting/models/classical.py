"""Classical machine-learning baselines: Ridge, k-NN and LightGBM (EXECUTION_PLAN step 1.5).

All three implement :class:`~trajair_forecasting.models.base.Forecaster` with
``family = "classical"`` and consume the same window cache as every other model:

- **Ridge** and **k-NN** standardise ``X`` with the training statistics of
  :class:`~trajair_forecasting.models.base.ModelContext` and flatten it into 68 features
  (11 steps × 6 motion/position features + the wind at ``t``).
- **LightGBM** keeps raw values (trees are scale-invariant) and appends seven
  hand-crafted features at ``t`` (horizontal speed, heading sine/cosine, climb rate, turn
  rate, distance and bearing to the runway origin), training one regressor per output
  coordinate (36) with early stopping on validation.
"""

import ctypes
import os
import sys
import uuid
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import Ridge as SklearnRidge
from sklearn.neighbors import KNeighborsRegressor

from trajair_forecasting.data.features import NEIGHBOR_COLUMNS
from trajair_forecasting.data.windows import WindowSet
from trajair_forecasting.models.base import Forecaster, ModelContext

STEP_FEATURES: list[str] = ["dx", "dy", "dz", "x", "y", "z"]
"""Per-step motion and position features included in the flattened vector."""

WIND_FEATURES: list[str] = ["wind_x", "wind_y"]
"""Wind features taken once at the last observed second ``t``."""

ENG_INPUT_FEATURES: list[str] = ["dx", "dy", "dz", "x", "y"]
"""Raw features needed to compute the hand-crafted features of LightGBM."""

KNN_WEIGHTS: tuple[str, ...] = ("uniform", "distance")
"""Supported distance-weighting modes for :class:`KNN`."""

MODEL_FILENAME = "model.joblib"
"""Local artefact written by :meth:`_ClassicalForecaster.save` (git-ignored)."""


def limit_lightgbm_threads() -> None:
    """Cap every OpenMP region of LightGBM at one thread, for the whole process.

    On macOS, LightGBM and PyTorch each load their own OpenMP runtime (``libomp.dylib``).
    The ``num_threads`` parameter of ``fit`` / ``predict`` does not reach every parallel
    region: loading a saved model (``joblib.load`` of the boosters parses the trees in
    parallel) crashes the process with a segmentation fault once PyTorch is loaded.
    LightGBM's global limit (``LGBM_SetMaxThreads``, C API since 4.1) covers all of them
    (EXECUTION_PLAN Appendix D, 1 Dec).
    """
    lgb.basic._LIB.LGBM_SetMaxThreads(ctypes.c_int(1))


def lightgbm_max_threads() -> int:
    """Return LightGBM's current global thread limit (``-1`` when none is set).

    Returns:
        The value of ``LGBM_GetMaxThreads``.
    """
    value = ctypes.c_int(0)
    lgb.basic._LIB.LGBM_GetMaxThreads(ctypes.byref(value))
    return value.value


def flatten_features(X: np.ndarray, context: ModelContext) -> np.ndarray:
    """Flatten ``(N, obs_len, F)`` windows into ``(N, 6 * obs_len + 2)`` tabular rows.

    Takes the motion/position features at every observed step and appends the wind at
    ``t`` once (68 features in the main protocol). Wind columns are included whenever
    present in ``context.feature_names``; so are the nearest-aircraft columns
    (``nb_dx, nb_dy, nb_dz, nb_dist, nb_present`` at ``t``, neighbour ablation).

    Args:
        X: Input windows ``(N, obs_len, F)``.
        context: Data context providing feature indices.

    Returns:
        Flattened float32 array of shape ``(N, 6 * obs_len [+ 2] [+ 5])``.
    """
    step_cols = context.feature_index(STEP_FEATURES)
    at_t = [name for name in (*WIND_FEATURES, *NEIGHBOR_COLUMNS) if name in context.feature_names]
    n = X.shape[0]
    step_part = X[:, :, step_cols].reshape(n, -1)
    if not at_t:
        return np.ascontiguousarray(step_part, dtype=np.float32)
    at_t_part = X[:, -1, context.feature_index(at_t)]
    return np.concatenate([step_part, at_t_part], axis=1).astype(np.float32)


def lightgbm_features(X: np.ndarray, context: ModelContext) -> np.ndarray:
    """Build LightGBM's tabular matrix: 68 raw features plus 7 hand-crafted features at ``t``.

    Hand-crafted features appended in order:

    1. horizontal speed ``hypot(dx, dy)`` at ``t`` (km/s);
    2. ``sin(heading)`` and ``cos(heading)`` at ``t`` where ``heading = atan2(dy, dx)``;
    3. climb rate ``dz`` at ``t`` (km/s);
    4. turn rate between ``t - 1`` and ``t``, wrapped to ``[-pi, pi]`` (rad/s, 0 if one step);
    5. distance ``hypot(x, y)`` to the runway origin ``(0, 0)`` at ``t`` (km);
    6. bearing ``atan2(-y, -x)`` from ``(x, y)`` to the runway origin ``(0, 0)`` at ``t`` (rad).

    Args:
        X: Raw input windows ``(N, obs_len, F)``.
        context: Data context providing feature indices.

    Returns:
        Float32 matrix of shape ``(N, 6 * obs_len [+ 2] + 7)`` (75 features in the main protocol).
    """
    base = flatten_features(X, context)
    dx_i, dy_i, dz_i, x_i, y_i = context.feature_index(ENG_INPUT_FEATURES)
    last = X[:, -1, :].astype(np.float64)
    dx_t, dy_t, dz_t = last[:, dx_i], last[:, dy_i], last[:, dz_i]
    x_t, y_t = last[:, x_i], last[:, y_i]

    speed_xy = np.hypot(dx_t, dy_t)
    heading_t = np.arctan2(dy_t, dx_t)
    if X.shape[1] >= 2:
        prev = X[:, -2, :].astype(np.float64)
        heading_prev = np.arctan2(prev[:, dy_i], prev[:, dx_i])
        turn_rate = ((heading_t - heading_prev + np.pi) % (2.0 * np.pi)) - np.pi
    else:
        turn_rate = np.zeros_like(heading_t)
    dist_origin = np.hypot(x_t, y_t)
    bearing_origin = np.arctan2(-y_t, -x_t)

    engineered = np.column_stack(
        [
            speed_xy,
            np.sin(heading_t),
            np.cos(heading_t),
            dz_t,
            turn_rate,
            dist_origin,
            bearing_origin,
        ]
    ).astype(np.float32)
    return np.concatenate([base, engineered], axis=1).astype(np.float32)


def _check_positive_int(value: Any, name: str, minimum: int = 1) -> int:
    """Validate an integer hyperparameter."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _check_number(value: Any, name: str, *, strictly_positive: bool = False) -> float:
    """Validate a real-valued hyperparameter."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if strictly_positive and number <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    if not strictly_positive and number < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return number


class _ClassicalForecaster(Forecaster):
    """Shared persistence and state checks for classical tabular baselines."""

    family = "classical"

    def __init__(self, params: dict[str, Any], context: ModelContext) -> None:
        super().__init__(params, context)
        context.feature_index(STEP_FEATURES)
        self._estimator: Any = None

    def _require_fitted(self) -> Any:
        """Return the fitted estimator or raise if :meth:`fit` / :meth:`load` has not run."""
        if self._estimator is None:
            raise RuntimeError(f"{type(self).__name__} must be fitted or loaded before predicting")
        return self._estimator

    def save(self, run_dir: Path) -> None:
        """Persist the fitted estimator atomically to ``<run_dir>/model.joblib``.

        Args:
            run_dir: Run folder.
        """
        estimator = self._require_fitted()
        target = Path(run_dir) / MODEL_FILENAME
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.parent / f".{target.name}.{uuid.uuid4().hex}.tmp"
        try:
            joblib.dump(estimator, tmp)
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                tmp.unlink()

    def load(self, run_dir: Path) -> None:
        """Restore the fitted estimator from ``<run_dir>/model.joblib``.

        Args:
            run_dir: Run folder.

        Raises:
            FileNotFoundError: If ``model.joblib`` is missing.
        """
        path = Path(run_dir) / MODEL_FILENAME
        if not path.is_file():
            raise FileNotFoundError(f"missing classical model file: {path}")
        self._estimator = joblib.load(path)


class Ridge(_ClassicalForecaster):
    """Multi-output Ridge regression on the standardised, flattened 68 features."""

    def __init__(self, params: dict[str, Any], context: ModelContext) -> None:
        """Initialise Ridge regression with regularisation ``alpha``.

        Args:
            params: Must contain ``alpha`` (non-negative float).
            context: Data context.
        """
        super().__init__(params, context)
        self.alpha = _check_number(params.get("alpha"), "alpha", strictly_positive=False)

    def _design_matrix(self, X: np.ndarray) -> np.ndarray:
        """Standardise and flatten inputs in float64 for well-conditioned linear solves."""
        return flatten_features(self.context.standardise(X), self.context).astype(np.float64)

    def fit(self, train: WindowSet, val: WindowSet, record: Any | None = None) -> None:
        """Fit multi-output Ridge regression on the training windows.

        Args:
            train: Training windows.
            val: Validation windows (unused).
            record: Run record (unused).
        """
        X_train = self._design_matrix(train.X)
        y_train = train.Y.reshape(len(train), -1).astype(np.float64)
        self._estimator = SklearnRidge(alpha=self.alpha).fit(X_train, y_train)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict offsets ``(N, T, 3)`` in km, float32."""
        estimator = self._require_fitted()
        pred = estimator.predict(self._design_matrix(X))
        return pred.reshape(X.shape[0], self.context.n_points, 3).astype(np.float32)

    def flops_per_sample(self) -> tuple[int | None, str]:
        """Count the operations of one prediction analytically.

        One prediction is a matrix-vector product with the fitted coefficients, ``F`` inputs
        by ``36`` outputs: one multiplication and one addition per coefficient, the same
        convention as PyTorch's counter for the networks' linear layers.

        Returns:
            ``(2 F 36, "analytical")`` (4,896 for the 68 inputs of the main protocol), or
            ``(None, "unavailable")`` before fitting.
        """
        if self._estimator is None:
            return None, "unavailable"
        return 2 * int(self._estimator.coef_.size), "analytical"

    def n_params(self) -> int:
        """Return the number of fitted weights and intercepts."""
        if self._estimator is None:
            return 0
        return int(self._estimator.coef_.size + self._estimator.intercept_.size)


class KNN(_ClassicalForecaster):
    """Multi-output k-nearest-neighbour regression on the standardised 68 features."""

    def __init__(self, params: dict[str, Any], context: ModelContext) -> None:
        """Initialise k-NN regression with ``n_neighbors`` and ``weights``.

        Args:
            params: Must contain ``n_neighbors`` (>= 1) and ``weights`` (``uniform`` or
                ``distance``).
            context: Data context.
        """
        super().__init__(params, context)
        self.n_neighbors = _check_positive_int(params.get("n_neighbors"), "n_neighbors")
        weights = params.get("weights")
        if weights not in KNN_WEIGHTS:
            raise ValueError(f"weights must be one of {list(KNN_WEIGHTS)}, got {weights!r}")
        self.weights: str = weights

    def _design_matrix(self, X: np.ndarray) -> np.ndarray:
        """Standardise and flatten inputs in float32."""
        return flatten_features(self.context.standardise(X), self.context)

    def fit(self, train: WindowSet, val: WindowSet, record: Any | None = None) -> None:
        """Index the training windows for nearest-neighbour lookup.

        Args:
            train: Training windows.
            val: Validation windows (unused).
            record: Run record (unused).
        """
        X_train = self._design_matrix(train.X)
        y_train = train.Y.reshape(len(train), -1)
        self._estimator = KNeighborsRegressor(
            n_neighbors=self.n_neighbors, weights=self.weights, n_jobs=-1
        ).fit(X_train, y_train)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict offsets ``(N, T, 3)`` in km, float32."""
        estimator = self._require_fitted()
        pred = estimator.predict(self._design_matrix(X))
        return pred.reshape(X.shape[0], self.context.n_points, 3).astype(np.float32)


class LightGBM(_ClassicalForecaster):
    """Per-output LightGBM regressors (36 boosters) with validation early stopping."""

    def __init__(self, params: dict[str, Any], context: ModelContext) -> None:
        """Initialise LightGBM regressors from YAML hyperparameters.

        Args:
            params: Must contain ``num_leaves``, ``learning_rate``, ``min_child_samples``,
                ``feature_fraction`` and ``lambda_l2``; optional ``num_boost_round``,
                ``early_stopping_rounds`` and ``seed``.
            context: Data context; inputs must include ``dx, dy, dz, x, y``.
        """
        super().__init__(params, context)
        context.feature_index(ENG_INPUT_FEATURES)
        self.num_leaves = _check_positive_int(params.get("num_leaves"), "num_leaves", minimum=2)
        self.learning_rate = _check_number(
            params.get("learning_rate"), "learning_rate", strictly_positive=True
        )
        self.min_child_samples = _check_positive_int(
            params.get("min_child_samples"), "min_child_samples"
        )
        self.feature_fraction = _check_number(
            params.get("feature_fraction"), "feature_fraction", strictly_positive=True
        )
        if self.feature_fraction > 1.0:
            raise ValueError(f"feature_fraction must be <= 1, got {self.feature_fraction!r}")
        self.lambda_l2 = _check_number(
            params.get("lambda_l2"), "lambda_l2", strictly_positive=False
        )
        self.num_boost_round = _check_positive_int(
            params.get("num_boost_round", 1000), "num_boost_round"
        )
        self.early_stopping_rounds = _check_positive_int(
            params.get("early_stopping_rounds", 50), "early_stopping_rounds"
        )
        self.seed = _check_positive_int(params.get("seed", 0), "seed", minimum=0)
        # macOS PyTorch wheels bundle a separate libomp.dylib; multi-threaded LightGBM
        # collides with it inside the same process (pytest, CLI, profiling).
        default_jobs = 1 if sys.platform == "darwin" else -1
        n_jobs = params.get("n_jobs", default_jobs)
        if isinstance(n_jobs, bool) or not isinstance(n_jobs, int) or n_jobs == 0 or n_jobs < -1:
            raise ValueError(f"n_jobs must be -1 or a positive integer, got {n_jobs!r}")
        self.n_jobs = n_jobs
        if sys.platform == "darwin" and n_jobs == 1:
            limit_lightgbm_threads()

    def _lgb_params(self) -> dict[str, Any]:
        """Build LightGBM training parameters."""
        return {
            "objective": "regression",
            "metric": "l2",
            "num_leaves": self.num_leaves,
            "learning_rate": self.learning_rate,
            "min_child_samples": self.min_child_samples,
            "feature_fraction": self.feature_fraction,
            "lambda_l2": self.lambda_l2,
            "deterministic": True,
            "seed": self.seed,
            "feature_fraction_seed": self.seed,
            "data_random_seed": self.seed,
            "force_col_wise": True,
            "verbose": -1,
            "n_jobs": self.n_jobs,
        }

    def fit(self, train: WindowSet, val: WindowSet, record: Any | None = None) -> None:
        """Fit one LightGBM booster per output coordinate with early stopping on ``val``.

        Args:
            train: Training windows.
            val: Validation windows used for early stopping per output.
            record: Run record (unused).
        """
        X_train = lightgbm_features(train.X, self.context)
        y_train = train.Y.reshape(len(train), -1)
        has_val = len(val) > 0
        X_val = lightgbm_features(val.X, self.context) if has_val else None
        y_val = val.Y.reshape(len(val), -1) if has_val else None

        lgb_params = self._lgb_params()
        boosters: list[lgb.Booster] = []
        n_outputs = 3 * self.context.n_points
        for j in range(n_outputs):
            y_j = np.ascontiguousarray(y_train[:, j])
            train_ds = lgb.Dataset(X_train, label=y_j, free_raw_data=False)
            valid_sets = [train_ds]
            callbacks: list[Any] = []
            if has_val and X_val is not None and y_val is not None:
                yv_j = np.ascontiguousarray(y_val[:, j])
                val_ds = lgb.Dataset(X_val, label=yv_j, reference=train_ds, free_raw_data=False)
                valid_sets = [val_ds]
                callbacks = [lgb.early_stopping(self.early_stopping_rounds, verbose=False)]
            booster = lgb.train(
                lgb_params,
                train_ds,
                num_boost_round=self.num_boost_round,
                valid_sets=valid_sets,
                callbacks=callbacks,
            )
            boosters.append(booster)
        self._estimator = boosters

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict offsets ``(N, T, 3)`` in km, float32."""
        boosters = self._require_fitted()
        X_feat = lightgbm_features(X, self.context)
        predict_kwargs = {"num_threads": self.n_jobs} if self.n_jobs > 0 else {}
        preds = np.column_stack([booster.predict(X_feat, **predict_kwargs) for booster in boosters])
        return preds.reshape(X.shape[0], self.context.n_points, 3).astype(np.float32)

    def n_params(self) -> int:
        """Return the total number of learned leaf values across all boosters."""
        if self._estimator is None:
            return 0
        return sum(
            int(tree["num_leaves"])
            for booster in self._estimator
            for tree in booster.dump_model()["tree_info"]
        )

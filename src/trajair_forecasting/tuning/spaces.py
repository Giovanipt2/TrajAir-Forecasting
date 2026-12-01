"""Search spaces of the models (EXECUTION_PLAN Appendix A).

Grid models list every value of each hyperparameter; the grid is their Cartesian product.
To add a grid model, add **one entry** to :data:`GRIDS`. Optuna spaces (LightGBM and the
networks) are defined in :data:`OPTUNA_SPACES` and sampled per trial via
:func:`sample_optuna_params`.

:data:`OPTUNA_SPACES_WIDE` holds the larger network spaces of the ablation re-tuning
(Phase 4, stage 3: longer histories and more input features may need bigger models); the
main study always uses the default spaces.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import optuna

GRIDS: dict[str, dict[str, list[Any]]] = {
    "constant_velocity": {"k": [1, 2, 3, 5]},
    "ridge": {"alpha": [float(10.0**e) for e in np.linspace(-3, 3, 13)]},
    "knn": {"n_neighbors": [1, 3, 5, 10, 20, 50], "weights": ["uniform", "distance"]},
}
"""Model name -> {hyperparameter: values}."""

TRAIN_PARAM_KEYS: frozenset[str] = frozenset({"lr", "batch_size"})
"""Hyperparameters belonging to ``train`` rather than ``params`` in model YAML files."""

SpaceSampler = Callable[[optuna.Trial], tuple[dict[str, Any], dict[str, Any]]]
"""Sample ``(model_params, train_params)`` from an Optuna trial."""


def _sample_network_train_params(trial: optuna.Trial) -> dict[str, Any]:
    """Sample shared network training hyperparameters (learning rate and batch size).

    Args:
        trial: Active Optuna trial.

    Returns:
        Dictionary with ``lr`` and ``batch_size``.
    """
    return {
        "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
    }


def _sample_lightgbm(trial: optuna.Trial) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sample LightGBM hyperparameters (EXECUTION_PLAN Appendix A)."""
    params = {
        "num_leaves": trial.suggest_int("num_leaves", 15, 255),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 200),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
    }
    return params, {}


def _sample_mlp(trial: optuna.Trial) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sample MLP architecture and training hyperparameters (EXECUTION_PLAN Appendix A)."""
    params = {
        "num_layers": trial.suggest_categorical("num_layers", [1, 2, 3]),
        "hidden_size": trial.suggest_categorical("hidden_size", [128, 256, 512]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
    }
    return params, _sample_network_train_params(trial)


def _sample_gru(trial: optuna.Trial) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sample GRU architecture and training hyperparameters (EXECUTION_PLAN Appendix A)."""
    params = {
        "num_layers": trial.suggest_categorical("num_layers", [1, 2, 3]),
        "hidden_size": trial.suggest_categorical("hidden_size", [32, 64, 128, 256]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
    }
    return params, _sample_network_train_params(trial)


def _sample_transformer(trial: optuna.Trial) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sample Transformer architecture and training hyperparameters (Appendix A)."""
    d_model = trial.suggest_categorical("d_model", [32, 64, 128])
    valid_heads = [h for h in (2, 4, 8) if d_model % h == 0]
    params = {
        "d_model": d_model,
        "num_heads": trial.suggest_categorical("num_heads", valid_heads),
        "num_layers": trial.suggest_categorical("num_layers", [1, 2, 3, 4]),
        "ff_mult": trial.suggest_categorical("ff_mult", [2, 4]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
    }
    return params, _sample_network_train_params(trial)


def _sample_mlp_wide(trial: optuna.Trial) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sample a larger MLP (ablation re-tuning, Appendix A "wide")."""
    params = {
        "num_layers": trial.suggest_categorical("num_layers", [2, 3, 4]),
        "hidden_size": trial.suggest_categorical("hidden_size", [256, 512, 1024]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.4),
    }
    return params, _sample_network_train_params(trial)


def _sample_gru_wide(trial: optuna.Trial) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sample a larger GRU (ablation re-tuning, Appendix A "wide")."""
    params = {
        "num_layers": trial.suggest_categorical("num_layers", [1, 2, 3]),
        "hidden_size": trial.suggest_categorical("hidden_size", [128, 256, 512]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.4),
    }
    return params, _sample_network_train_params(trial)


def _sample_transformer_wide(trial: optuna.Trial) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sample a larger Transformer (ablation re-tuning, Appendix A "wide")."""
    params = {
        "d_model": trial.suggest_categorical("d_model", [64, 128, 256]),
        "num_heads": trial.suggest_categorical("num_heads", [4, 8]),
        "num_layers": trial.suggest_categorical("num_layers", [1, 2, 3, 4, 6]),
        "ff_mult": trial.suggest_categorical("ff_mult", [2, 4]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.4),
    }
    return params, _sample_network_train_params(trial)


OPTUNA_SPACES: dict[str, SpaceSampler] = {
    "lightgbm": _sample_lightgbm,
    "mlp": _sample_mlp,
    "gru": _sample_gru,
    "transformer": _sample_transformer,
}
"""Model name -> Optuna sampler function."""

OPTUNA_SPACES_WIDE: dict[str, SpaceSampler] = {
    "mlp": _sample_mlp_wide,
    "gru": _sample_gru_wide,
    "transformer": _sample_transformer_wide,
}
"""Model name -> larger Optuna sampler, for the ablation re-tuning (networks only)."""

SPACES: dict[str, dict[str, SpaceSampler]] = {
    "default": OPTUNA_SPACES,
    "wide": OPTUNA_SPACES_WIDE,
}
"""Space name (``tune --space``) -> samplers."""


def sample_optuna_params(
    model: str, trial: optuna.Trial, space: str = "default"
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sample ``(model_params, train_params)`` for ``model`` from an Optuna trial.

    Args:
        model: Model name with an entry in the chosen space.
        trial: Active Optuna trial.
        space: ``default`` (:data:`OPTUNA_SPACES`) or ``wide`` (:data:`OPTUNA_SPACES_WIDE`).

    Returns:
        Tuple ``(model_params, train_params)``.

    Raises:
        KeyError: If the space is unknown or has no entry for ``model``.
    """
    if space not in SPACES:
        raise KeyError(f"unknown search space '{space}'; available: {sorted(SPACES)}")
    samplers = SPACES[space]
    if model not in samplers:
        raise KeyError(f"no {space} Optuna space for '{model}'; models: {sorted(samplers)}")
    return samplers[model](trial)


def split_optuna_params(best_params: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split flat Optuna ``best_params`` into ``(model_params, train_params)``.

    Args:
        best_params: Flat dictionary of best hyperparameters from an Optuna study.

    Returns:
        Tuple ``(model_params, train_params)`` suitable for ``configs/models/<model>.yaml``.
    """
    model_params = {k: v for k, v in best_params.items() if k not in TRAIN_PARAM_KEYS}
    train_params = {k: v for k, v in best_params.items() if k in TRAIN_PARAM_KEYS}
    return model_params, train_params

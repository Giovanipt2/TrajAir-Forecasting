"""Grid search on validation for the models with a small discrete space (EXECUTION_PLAN 1.4–1.5).

``trajair tune --model <name>`` fits the model for every combination of
:data:`~trajair_forecasting.tuning.spaces.GRIDS` on the training windows, scores it by
validation ADE, writes the table to ``runs/tune_<name>/grid.csv`` and the best values to the
``params`` of ``configs/models/<name>.yaml``. The test split is never used.
"""

import io
import itertools
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from trajair_forecasting.config import DEFAULT_CONFIG_DIR, load_experiment_config, load_run_config
from trajair_forecasting.data.cache import load_window_set, prepare_data
from trajair_forecasting.data.download import DEFAULT_DATA_ROOT
from trajair_forecasting.evaluation.metrics import overall_metrics
from trajair_forecasting.models import build_model
from trajair_forecasting.models.base import ModelContext
from trajair_forecasting.registry.run import DEFAULT_RUNS_ROOT
from trajair_forecasting.tuning.spaces import GRIDS
from trajair_forecasting.utils.io import atomic_write_text


@dataclass(frozen=True)
class GridResult:
    """Outcome of a grid search.

    Attributes:
        model: Model name.
        best_params: Best combination (the hyperparameters of the grid only).
        table: One row per combination: its values, ``val_ade``, ``val_fde``, ``fit_time_s``.
        results_path: Where the table was written.
        config_path: The updated model configuration file.
    """

    model: str
    best_params: dict[str, Any]
    table: pd.DataFrame
    results_path: Path
    config_path: Path


def grid_search(
    model: str,
    experiment: str = "main",
    config_dir: Path = DEFAULT_CONFIG_DIR,
    data_root: Path = DEFAULT_DATA_ROOT,
    cache_root: Path | None = None,
    runs_root: Path = DEFAULT_RUNS_ROOT,
) -> GridResult:
    """Search a model's grid on validation and store the best values in its configuration.

    Args:
        model: Model name with an entry in ``GRIDS``.
        experiment: Experiment whose data configuration is used (default ``main``).
        config_dir: Configuration folder.
        data_root: Folder that contains the week folders.
        cache_root: Root of the caches (default: ``<data_root>/cache``).
        runs_root: Root folder of all runs.

    Returns:
        The search result; ties are broken by grid order.

    Raises:
        KeyError: If the model has no grid.
    """
    if model not in GRIDS:
        raise KeyError(f"no grid for '{model}'; grid models: {sorted(GRIDS)}")
    grid = GRIDS[model]
    exp = load_experiment_config(experiment, config_dir)
    base = load_run_config(experiment, model, exp.seeds[0], config_dir)
    cache_dir, _ = prepare_data(base.data, data_root, cache_root or Path(data_root) / "cache")
    context = ModelContext.from_cache(cache_dir, base.data)
    train, val = load_window_set(cache_dir, "train"), load_window_set(cache_dir, "val")

    rows = []
    for values in itertools.product(*grid.values()):
        combo = dict(zip(grid, values, strict=True))
        candidate = build_model(model, {**base.model.params, **combo}, context)
        start = time.perf_counter()
        candidate.fit(train, val, None)
        fit_time = time.perf_counter() - start
        predicted = val.p_last[:, None, :].astype(np.float64) + candidate.predict(val.X)
        metrics = overall_metrics(predicted, val.P_true)
        rows.append(
            {
                **combo,
                "val_ade": metrics["ade"],
                "val_fde": metrics["fde"],
                "fit_time_s": round(fit_time, 3),
            }
        )
    table = pd.DataFrame(rows)
    best_index = int(np.argmin(table["val_ade"].to_numpy()))  # first minimum: grid order
    best = {key: _plain(rows[best_index][key]) for key in grid}  # original types (int stays int)

    results_path = Path(runs_root) / f"tune_{model}" / "grid.csv"
    buffer = io.StringIO()
    table.to_csv(buffer, index=False, lineterminator="\n")
    atomic_write_text(results_path, buffer.getvalue())
    config_path = config_dir / "models" / f"{model}.yaml"
    _write_params(config_path, model, best)
    return GridResult(model, best, table, results_path, config_path)


def _plain(value: Any) -> Any:
    """Convert a NumPy scalar to the matching Python value (for YAML).

    Args:
        value: Value read from the results table.

    Returns:
        A plain ``int``, ``float``, ``bool`` or ``str``.
    """
    return value.item() if isinstance(value, np.generic) else value


def _write_params(path: Path, model: str, best: dict[str, Any]) -> None:
    """Write tuned hyperparameters into a model configuration file.

    The other keys (``family``, ``train``) are kept; comments are replaced by a header that
    says where the values come from.

    Args:
        path: ``configs/models/<model>.yaml``.
        model: Model name.
        best: Tuned hyperparameters, merged into ``params``.
    """
    content = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    content["params"] = {**content.get("params", {}), **best}
    date = datetime.now(UTC).date().isoformat()
    header = (
        f"# Tuned by `trajair tune --model {model}` on {date}: grid search on validation ADE\n"
        f"# (search space: EXECUTION_PLAN Appendix A; results: runs/tune_{model}/grid.csv).\n"
    )
    atomic_write_text(path, header + yaml.safe_dump(content, sort_keys=False))

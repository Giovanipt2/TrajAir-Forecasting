"""Training runs of the models that fit in one go: physics and classical (EXECUTION_PLAN 1.4).

A run is started by ``trajair train`` once the checkpointer has decided to start it
(``resolve_run_state``). The model is fitted on the training windows, saved in the run
folder, evaluated on validation (predictions + ``metrics.json``), and the run is closed with
one ``history.csv`` row (§4.4: the validation columns plus ``fit_time_s``). Networks use the
trainer of step 2.1 instead.
"""

import time
from pathlib import Path

from trajair_forecasting.config import RunConfig
from trajair_forecasting.data.cache import load_window_set, prepare_data
from trajair_forecasting.data.download import DEFAULT_DATA_ROOT
from trajair_forecasting.evaluation.evaluate import evaluate_model
from trajair_forecasting.models import build_model
from trajair_forecasting.models.base import ModelContext
from trajair_forecasting.registry.run import DEFAULT_RUNS_ROOT, RunRecord
from trajair_forecasting.registry.state import RunAction


def train_fitted_model(
    config: RunConfig,
    action: RunAction,
    runs_root: Path = DEFAULT_RUNS_ROOT,
    data_root: Path = DEFAULT_DATA_ROOT,
    cache_root: Path | None = None,
    command: str | None = None,
) -> RunRecord:
    """Fit, save and evaluate (validation) one physics or classical run.

    Args:
        config: Resolved run configuration (family ``physics`` or ``classical``).
        action: The checkpointer's decision; only ``start`` is accepted (these models have
            no ``last.pt`` to resume from).
        runs_root: Root folder of all runs.
        data_root: Folder that contains the week folders.
        cache_root: Root of the caches (default: ``<data_root>/cache``).
        command: Command line recorded in ``meta.json`` (default: the current one).

    Returns:
        The completed run.

    Raises:
        ValueError: If the model is a network or the action is not ``start``.
        Exception: Whatever fitting raises; the run is then marked ``failed``.
    """
    if config.model.family == "deep":
        raise ValueError(
            f"'{config.model.name}' is a network: it is trained by the trainer (step 2.1)"
        )
    if action != "start":
        raise ValueError(f"a {config.model.family} run can only start, not '{action}'")
    cache_dir, _ = prepare_data(config.data, data_root, cache_root or Path(data_root) / "cache")
    train, val = load_window_set(cache_dir, "train"), load_window_set(cache_dir, "val")
    model = build_model(
        config.model.name, config.model.params, ModelContext.from_cache(cache_dir, config.data)
    )

    record = RunRecord(
        config.experiment.name,
        config.model.name,
        config.seed,
        config,
        runs_root=runs_root,
        device="cpu",
        command=command,
        overwrite=True,
    )
    try:
        record.update_meta(data_fingerprint=cache_dir.name, n_train=len(train), n_val=len(val))
        record.log(f"fitting {config.model.name} on {len(train):,} windows")
        start = time.perf_counter()
        model.fit(train, val, record)
        fit_time = time.perf_counter() - start
        model.save(record.run_dir)

        metrics, table = evaluate_model(model, val, "val", checkpoint="fitted")
        record.write_predictions("val", table)
        record.write_metrics("val", metrics)
        overall = metrics["overall"]
        record.log_epoch(
            epoch=1,
            val_ade=overall["ade"],
            val_fde=overall["fde"],
            val_ade_horiz=overall["ade_horiz"],
            val_err_z=overall["err_z"],
            fit_time_s=round(fit_time, 3),
        )
        record.update_meta(
            n_params=model.n_params(),
            epochs_run=1,
            best_epoch=1,
            best_val_ade=overall["ade"],
            stopped_by="fit",
            train_time_s=round(fit_time, 3),
        )
        record.log(f"validation ADE {overall['ade']:.3f} km, FDE {overall['fde']:.3f} km")
        record.finish("completed")
    except BaseException:
        record.finish("failed")
        raise
    return record

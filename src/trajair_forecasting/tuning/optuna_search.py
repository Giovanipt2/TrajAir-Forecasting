"""Optuna hyperparameter search on validation (EXECUTION_PLAN steps 1.5 and 2.3).

``trajair tune --model <name> --trials <N>`` runs a persistent SQLite Optuna study
(``runs/optuna_<model>/study.db``) with TPE sampling and median pruning:

- LightGBM fits on the training windows and returns validation ADE;
- networks run light trials (``runs/optuna_<model>/trial_<nnn>/``, no checkpoints or
  figures, capped at ``max_epochs=60`` and ``patience=8``) and report validation ADE at
  each epoch for pruning.

At the end, the best hyperparameters are written to ``configs/models/<model>.yaml`` and
the history / importance plots are saved as ``report/figures/optuna/<model>/history.png`` and
``importances.png`` (:func:`study_figures_dir`). The test split is never used.

**Other experiments never touch the main study or the model YAML files.** With
``--experiment <name>`` other than ``main`` (ablation re-tuning, Phase 4), the experiment
must list a single model, and:

- the study and its trials live in ``runs/<name>/optuna_<model>/``;
- the best values are written to the ``overrides`` of ``configs/experiments/<name>.yaml``
  (``model.params.<key>`` and ``train.<key>``), so the experiment file records everything
  it changes;
- the plots go to ``report/figures/optuna/<model>/<name>/`` (``history.png``,
  ``importances.png``).

``space="wide"`` samples the larger network spaces of the re-tuning, and ``timeout_min``
stops the study after that many minutes even if fewer trials ran. When the training
settings ask for position noise, network trials train with it (``training.augment``).
"""

import dataclasses
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import yaml
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from optuna.visualization.matplotlib import plot_optimization_history, plot_param_importances

from trajair_forecasting.config import (
    DEFAULT_CONFIG_DIR,
    RunConfig,
    load_experiment_config,
    load_run_config,
)
from trajair_forecasting.data.cache import load_window_set, prepare_data
from trajair_forecasting.data.download import DEFAULT_DATA_ROOT
from trajair_forecasting.data.windows import WindowSet
from trajair_forecasting.evaluation.metrics import overall_metrics
from trajair_forecasting.models import build_model
from trajair_forecasting.models.base import ModelContext
from trajair_forecasting.registry.run import DEFAULT_RUNS_ROOT, RunRecord
from trajair_forecasting.training.augment import augment_for
from trajair_forecasting.tuning.spaces import (
    SPACES,
    sample_optuna_params,
    split_optuna_params,
)
from trajair_forecasting.utils.device import get_device
from trajair_forecasting.utils.io import atomic_write_text
from trajair_forecasting.utils.seed import set_seed

OPTUNA_MAX_EPOCHS = 60
"""Epoch cap for network Optuna trials (EXECUTION_PLAN step 2.3)."""

OPTUNA_PATIENCE = 8
"""Early-stopping patience for network Optuna trials (EXECUTION_PLAN step 2.3)."""

OPTUNA_PRUNER_WARMUP = 5
"""Warmup epochs before ``MedianPruner`` can prune a network trial."""

MAIN_EXPERIMENT = "main"
"""The only experiment whose tuning writes ``configs/models/`` and ``runs/optuna_<model>/``."""


def study_dir_for(model: str, experiment: str, runs_root: Path = DEFAULT_RUNS_ROOT) -> Path:
    """Return the folder of a model's Optuna study for an experiment.

    Args:
        model: Model name.
        experiment: Experiment name.
        runs_root: Root folder of all runs.

    Returns:
        ``<runs_root>/optuna_<model>`` for ``main``, otherwise
        ``<runs_root>/<experiment>/optuna_<model>`` (inside the experiment's own folder).
    """
    if experiment == MAIN_EXPERIMENT:
        return Path(runs_root) / f"optuna_{model}"
    return Path(runs_root) / experiment / f"optuna_{model}"


@dataclass(frozen=True)
class OptunaResult:
    """Outcome of an Optuna hyperparameter search.

    Attributes:
        model: Model name.
        best_params: Best hyperparameters found across completed trials.
        best_value: Best validation ADE (km) achieved.
        storage_path: Path to the SQLite ``study.db`` file.
        config_path: Updated model YAML configuration file.
        figure_paths: Saved Optuna matplotlib figures.
    """

    model: str
    best_params: dict[str, Any]
    best_value: float
    storage_path: Path
    config_path: Path
    figure_paths: tuple[Path, ...]


def optuna_search(
    model: str,
    trials: int = 20,
    experiment: str = "main",
    config_dir: Path = DEFAULT_CONFIG_DIR,
    data_root: Path = DEFAULT_DATA_ROOT,
    cache_root: Path | None = None,
    runs_root: Path = DEFAULT_RUNS_ROOT,
    report_dir: Path = Path("report"),
    device: str = "auto",
    *,
    max_epochs: int = OPTUNA_MAX_EPOCHS,
    patience: int = OPTUNA_PATIENCE,
    space: str = "default",
    timeout_min: float | None = None,
) -> OptunaResult:
    """Run an Optuna study on validation and write the best values to the model YAML.

    Args:
        model: Model name with an entry in :data:`~trajair_forecasting.tuning.spaces.OPTUNA_SPACES`.
        trials: Number of Optuna trials to execute.
        experiment: Experiment whose data configuration is used (default ``main``).
        config_dir: Configuration folder.
        data_root: Folder that contains the week folders.
        cache_root: Root of the caches (default: ``<data_root>/cache``).
        runs_root: Root folder of all runs.
        report_dir: Report root folder where ``figures/optuna_<model>_*.png`` are saved.
        device: PyTorch device preference for network trials (``auto``, ``cpu``, ``mps``,
            ``cuda``).
        max_epochs: Epoch cap per network trial (default 60).
        patience: Early-stopping patience per network trial (default 8).
        space: Search space, ``default`` or ``wide`` (larger networks, ablation re-tuning).
        timeout_min: Stop starting new trials after this many minutes (``None``: no limit).

    Returns:
        Summary of the completed study.

    Raises:
        KeyError: If the space is unknown or has no entry for ``model``.
        ValueError: If ``trials < 1``, ``timeout_min`` is not positive, a non-main
            experiment lists more than one model, or no trial completed successfully.
    """
    if space not in SPACES or model not in SPACES[space]:
        raise KeyError(
            f"no {space} Optuna space for '{model}'; models: {sorted(SPACES.get(space, {}))}"
        )
    if trials < 1:
        raise ValueError(f"trials must be at least 1, got {trials}")
    if timeout_min is not None and timeout_min <= 0:
        raise ValueError(f"timeout_min must be positive, got {timeout_min}")

    exp = load_experiment_config(experiment, config_dir)
    if experiment != MAIN_EXPERIMENT and list(exp.models) != [model]:
        raise ValueError(
            f"tuning experiment '{experiment}' must list only '{model}' (its tuned values go "
            f"to the experiment's overrides, shared by all its models); it lists {exp.models}"
        )
    base = load_run_config(experiment, model, exp.seeds[0], config_dir)
    cache_dir, _ = prepare_data(base.data, data_root, cache_root or Path(data_root) / "cache")
    context = ModelContext.from_cache(cache_dir, base.data)
    train, val = load_window_set(cache_dir, "train"), load_window_set(cache_dir, "val")
    resolved_device = get_device(device) if base.model.family == "deep" else None

    study_dir = study_dir_for(model, experiment, runs_root)
    study_dir.mkdir(parents=True, exist_ok=True)
    storage_path = study_dir / "study.db"
    study = optuna.create_study(
        direction="minimize",
        sampler=TPESampler(seed=0),
        pruner=MedianPruner(n_warmup_steps=OPTUNA_PRUNER_WARMUP),
        storage=f"sqlite:///{storage_path.as_posix()}",
        study_name=model,
        load_if_exists=True,
    )

    def objective(trial: optuna.Trial) -> float:
        model_params, train_params = sample_optuna_params(model, trial, space)
        if base.model.family == "deep":
            return _run_network_trial(
                trial=trial,
                base=base,
                model_params=model_params,
                train_params=train_params,
                context=context,
                train=train,
                val=val,
                study_dir=study_dir,
                data_fingerprint=cache_dir.name,
                device=resolved_device,
                max_epochs=max_epochs,
                patience=patience,
            )
        return _run_classical_trial(
            model=model,
            base_params=base.model.params,
            model_params=model_params,
            context=context,
            train=train,
            val=val,
        )

    study.optimize(
        objective,
        n_trials=trials,
        timeout=timeout_min * 60 if timeout_min is not None else None,
    )

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise ValueError(f"Optuna study for '{model}' finished with no completed trials")

    best_params = {key: _plain(value) for key, value in study.best_params.items()}
    best_model_params, best_train_params = split_optuna_params(best_params)
    if experiment == MAIN_EXPERIMENT:
        config_path = config_dir / "models" / f"{model}.yaml"
        _write_optuna_params(config_path, model, best_model_params, best_train_params)
    else:
        config_path = config_dir / "experiments" / f"{experiment}.yaml"
        _write_experiment_overrides(config_path, model, best_model_params, best_train_params)
    figure_paths = _save_study_figures(
        study, study_figures_dir(model, experiment, Path(report_dir) / "figures")
    )
    return OptunaResult(
        model=model,
        best_params=best_params,
        best_value=float(study.best_value),
        storage_path=storage_path,
        config_path=config_path,
        figure_paths=figure_paths,
    )


def _run_classical_trial(
    *,
    model: str,
    base_params: dict[str, Any],
    model_params: dict[str, Any],
    context: ModelContext,
    train: WindowSet,
    val: WindowSet,
) -> float:
    """Fit a classical Optuna candidate and return its validation ADE."""
    candidate = build_model(model, {**base_params, **model_params}, context)
    candidate.fit(train, val, None)
    predicted = val.p_last[:, None, :].astype(np.float64) + candidate.predict(val.X)
    metrics = overall_metrics(predicted, val.P_true)
    return float(metrics["ade"])


def _run_network_trial(
    *,
    trial: optuna.Trial,
    base: RunConfig,
    model_params: dict[str, Any],
    train_params: dict[str, Any],
    context: ModelContext,
    train: WindowSet,
    val: WindowSet,
    study_dir: Path,
    data_fingerprint: str,
    device: Any,
    max_epochs: int,
    patience: int,
) -> float:
    """Run a light network trial with per-epoch pruning and return best validation ADE."""
    assert base.train is not None
    trial_model = dataclasses.replace(base.model, params={**base.model.params, **model_params})
    trial_train = dataclasses.replace(
        base.train,
        max_epochs=max_epochs,
        patience=patience,
        **train_params,
    )
    trial_config = dataclasses.replace(base, model=trial_model, train=trial_train, seed=0)

    trial_dir = study_dir / f"trial_{trial.number:03d}"
    record = RunRecord(
        base.experiment.name,
        base.model.name,
        0,
        trial_config,
        run_dir=trial_dir,
        device=device,
        overwrite=True,
    )
    set_seed(0)
    candidate = build_model(base.model.name, trial_model.params, context)
    candidate.device = device
    candidate.augment = augment_for(trial_train, context.feature_names)
    record.update_meta(
        trial_number=trial.number,
        data_fingerprint=data_fingerprint,
        n_train=len(train),
        n_val=len(val),
        n_params=candidate.n_params(),
    )

    def _epoch_callback(epoch: int, row: dict[str, Any]) -> None:
        trial.report(float(row["val_ade"]), step=epoch)
        if trial.should_prune():
            record.update_meta(stopped_by="pruned")
            record.finish("completed")
            raise optuna.TrialPruned()

    try:
        candidate.fit(
            train,
            val,
            record,
            checkpoints=False,
            figures=False,
            epoch_callback=_epoch_callback,
        )
    except optuna.TrialPruned:
        raise
    except BaseException:
        record.finish("failed")
        raise

    outcome = candidate.outcome
    assert outcome is not None
    record.update_meta(
        epochs_run=outcome.epochs_run,
        best_epoch=outcome.best_epoch,
        best_val_ade=outcome.best_val_ade,
        stopped_by=outcome.stopped_by,
        train_time_s=outcome.train_time_s,
    )
    record.finish("completed")
    return float(outcome.best_val_ade)


def _plain(value: Any) -> Any:
    """Convert NumPy scalars to plain Python types for YAML serialization."""
    return value.item() if isinstance(value, np.generic) else value


def _write_optuna_params(
    path: Path,
    model: str,
    model_params: dict[str, Any],
    train_params: dict[str, Any],
) -> None:
    """Write tuned hyperparameters into ``configs/models/<model>.yaml``."""
    content = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    content["params"] = {**content.get("params", {}), **model_params}
    if train_params:
        content["train"] = {**content.get("train", {}), **train_params}
    date = datetime.now(UTC).date().isoformat()
    header = (
        f"# Tuned by `trajair tune --model {model}` on {date}: Optuna search on validation ADE\n"
        f"# (search space: EXECUTION_PLAN Appendix A; study: runs/optuna_{model}/study.db).\n"
    )
    atomic_write_text(path, header + yaml.safe_dump(content, sort_keys=False))


def _write_experiment_overrides(
    path: Path,
    model: str,
    model_params: dict[str, Any],
    train_params: dict[str, Any],
) -> None:
    """Write tuned hyperparameters into the ``overrides`` of an experiment file.

    Model hyperparameters become ``model.params.<key>`` and training ones ``train.<key>``;
    the other overrides (for example the data changes of the ablation) are kept.

    Args:
        path: ``configs/experiments/<experiment>.yaml``.
        model: Tuned model (the experiment's only model).
        model_params: Best model hyperparameters.
        train_params: Best training hyperparameters (``lr``, ``batch_size``).
    """
    content = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    overrides = dict(content.get("overrides") or {})
    overrides.update({f"model.params.{key}": value for key, value in model_params.items()})
    overrides.update({f"train.{key}": value for key, value in train_params.items()})
    content["overrides"] = overrides
    date = datetime.now(UTC).date().isoformat()
    header = (
        f"# Tuned by `trajair tune --model {model} --experiment {content.get('name')}` on "
        f"{date}:\n# Optuna on validation ADE; the model.params / train overrides are the best "
        "trial\n# (study: runs/<experiment>/optuna_<model>/study.db).\n"
    )
    atomic_write_text(path, header + yaml.safe_dump(content, sort_keys=False))


def study_figures_dir(model: str, experiment: str, figures_root: Path) -> Path:
    """Return the folder of a study's history and importance plots.

    Args:
        model: Tuned model.
        experiment: Experiment of the study.
        figures_root: Root of the report figures (``report/figures``).

    Returns:
        ``<figures_root>/optuna/<model>`` for the main study, and
        ``<figures_root>/optuna/<model>/<experiment>`` for the study of another experiment
        (a model can have both, e.g. ``optuna/gru`` and ``optuna/gru/abl_tuned_gru``).
    """
    folder = Path(figures_root) / "optuna" / model
    return folder if experiment == MAIN_EXPERIMENT else folder / experiment


def _save_study_figures(study: optuna.Study, figures_dir: Path) -> tuple[Path, ...]:
    """Save Optuna optimization history and parameter importances to PNG files.

    Args:
        study: Finished study.
        figures_dir: Folder of the study's figures (:func:`study_figures_dir`); the files
            are ``history.png`` and ``importances.png``.

    Returns:
        The saved files.
    """
    matplotlib.use("Agg")
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    history_path = figures_dir / "history.png"
    ax = plot_optimization_history(study)
    fig = ax.get_figure()
    if fig is not None:
        fig.savefig(history_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
        saved.append(history_path)

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if len(completed) >= 2:
        try:
            importances_path = figures_dir / "importances.png"
            ax = plot_param_importances(study)
            fig = ax.get_figure()
            if fig is not None:
                fig.savefig(importances_path, bbox_inches="tight", dpi=150)
                plt.close(fig)
                saved.append(importances_path)
        except (ValueError, RuntimeError):
            pass

    return tuple(saved)

"""What to do with a run before training it: start, skip, resume or conflict (§4.5, step 0.6).

The decision only reads the run folder, so it is safe to call for ``--dry-run``:

=====================================================  ===========
What the run folder contains                           Action
=====================================================  ===========
nothing (no folder, or no ``meta.json``)               ``start``
a ``config_hash`` different from the current one       ``conflict`` (``start`` with ``force``)
``status: completed``                                  ``skip``
``checkpoints/last.pt`` (status not completed)         ``resume``
no ``last.pt`` (died before the first epoch)           ``start`` (restart from scratch)
=====================================================  ===========

The hash is checked first, so a completed or resumable run is never skipped or resumed
under a configuration it was not trained with. When the action is ``start`` on an existing
folder, the caller creates the :class:`~trajair_forecasting.registry.run.RunRecord` with
``overwrite=True``: there is nothing to lose (or a human asked for ``--force``).
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from trajair_forecasting.config import (
    DEFAULT_CONFIG_DIR,
    config_hash,
    load_experiment_config,
    load_run_config,
)
from trajair_forecasting.registry.checkpoint import last_checkpoint_path
from trajair_forecasting.registry.run import DEFAULT_RUNS_ROOT, run_dir_for

RunAction = Literal["start", "skip", "resume", "conflict"]
"""Decision returned by :func:`resolve_run_state`."""


def resolve_run_state(run_dir: Path, config_hash: str, force: bool = False) -> RunAction:
    """Decide whether a run must start, be skipped, be resumed or is in conflict.

    Args:
        run_dir: Folder of the run (it may not exist yet).
        config_hash: Hash of the current configuration of the run.
        force: Restart a run whose saved configuration differs (``--force``, human only).

    Returns:
        ``"start"``, ``"skip"``, ``"resume"`` or ``"conflict"``.
    """
    meta_path = Path(run_dir) / "meta.json"
    if not meta_path.is_file():
        return "start"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("config_hash") != config_hash:
        return "start" if force else "conflict"
    if meta.get("status") == "completed":
        return "skip"
    if last_checkpoint_path(run_dir).is_file():
        return "resume"
    return "start"


@dataclass(frozen=True)
class PlannedRun:
    """One run selected by a ``train`` command, with the action the checkpointer would take.

    Attributes:
        experiment: Experiment name.
        model: Model name.
        seed: Seed of the run.
        run_dir: Folder of the run.
        action: ``"start"``, ``"skip"``, ``"resume"`` or ``"conflict"``.
    """

    experiment: str
    model: str
    seed: int
    run_dir: Path
    action: RunAction


def _unique[T](values: Sequence[T]) -> list[T]:
    """Remove repeated values, keeping the first occurrence of each.

    Args:
        values: Values in order.

    Returns:
        The values without repetitions, in their original order.
    """
    return list(dict.fromkeys(values))


def plan_runs(
    experiment: str,
    models: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    force: bool = False,
    config_dir: Path = DEFAULT_CONFIG_DIR,
    runs_root: Path = DEFAULT_RUNS_ROOT,
) -> list[PlannedRun]:
    """List the runs a ``train`` command selects and the action for each, without changing anything.

    Networks run every selected seed. Physics and classical models are deterministic, so
    they run only the first selected seed (``seed_1`` in the main experiment).

    Args:
        experiment: Experiment name.
        models: Models to run; defaults to every model of the experiment.
        seeds: Seeds to run; defaults to the experiment's seeds.
        force: Plan a restart for runs whose saved configuration differs (``--force``).
        config_dir: Configuration folder.
        runs_root: Root folder of all runs.

    Returns:
        The planned runs, in the order of the models and then of the seeds.

    Raises:
        ConfigError: If the experiment or a model configuration is invalid, or a model is
            not part of the experiment.
    """
    exp = load_experiment_config(experiment, config_dir)
    models = _unique(models or exp.models)
    seeds = _unique(seeds or exp.seeds)
    planned = []
    for model in models:
        family = load_run_config(experiment, model, seeds[0], config_dir).model.family
        for seed in seeds if family == "deep" else seeds[:1]:
            config = load_run_config(experiment, model, seed, config_dir)
            run_dir = run_dir_for(experiment, model, seed, runs_root)
            action = resolve_run_state(run_dir, config_hash(config), force)
            planned.append(PlannedRun(experiment, model, seed, run_dir, action))
    return planned

"""Command-line entry point of the ``trajair`` tool (EXECUTION_PLAN §4.3, step 0.8).

Every subcommand of the project is declared here. Implemented so far:

- ``download-data`` (step 0.2);
- ``prepare-data`` (step 1.3): windows, validation split, scalers and cache;
- ``train`` for physics and classical models, ``evaluate --split val`` and ``tune`` for grid
  models (step 1.4); ``train`` for networks, with automatic resume (step 2.1);
- ``train --dry-run``: prints, for each selected run, what the checkpointer would do
  (start, skip, resume or conflict) without training anything;
- ``tune --dry-run``: prints the search that would run (grid size, or the Optuna study
  and its existing trials) and the files it would write, without training anything;
- ``tune --experiment <ablation>``: tunes on an ablation's data without touching the main
  study or the model YAML files (see ``tuning.optuna_search``), with ``--space wide`` and
  ``--timeout-min`` for the re-tuning;
- the test lock of ``evaluate --split test`` (§4.6): refused unless the experiment has
  ``test_unlocked: true``; ``evaluate`` refits a classical run whose ``model.joblib`` is
  missing (it must reproduce the recorded validation ADE);
- ``intervals`` (step 3.5): scene-bootstrap intervals, paired comparisons and ablation
  gains, from the saved predictions;
- ``figures`` (step 3.4): the report figures of ``report/figures/{results,training,
  qualitative,ensembles}/``;
- ``aggregate`` (step 3.3): ``results/<experiment>_runs.csv`` / ``_summary.csv`` and the
  LaTeX tables of ``report/tables/``, from the run and ensemble folders;
- ``profile`` (step 3.2): latency and FLOPs of completed runs, written to ``meta.json``;
- ``ensemble`` (step 2.6): builds the ensembles of ``configs/ensembles.yaml`` from their
  members' saved predictions (nothing is trained), with ``--dry-run`` and the same test lock
  as the members' experiment.

Model-running subcommands share the common options ``--device``, ``--force`` and
``--dry-run``.
"""

import argparse
import math
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import optuna

from trajair_forecasting.config import (
    DEFAULT_CONFIG_DIR,
    ConfigError,
    DataConfig,
    load_data_config,
    load_experiment_config,
    load_run_config,
)
from trajair_forecasting.data.cache import load_json, prepare_data
from trajair_forecasting.data.download import DataIntegrityError, download_data
from trajair_forecasting.evaluation.aggregate import aggregate
from trajair_forecasting.evaluation.ensemble import (
    DEFAULT_ENSEMBLES_FILE,
    build_ensemble,
    load_ensemble_specs,
    plan_ensemble,
)
from trajair_forecasting.evaluation.evaluate import evaluate_run
from trajair_forecasting.evaluation.intervals import write_intervals
from trajair_forecasting.evaluation.profile import profile_run
from trajair_forecasting.models import MODEL_CLASSES
from trajair_forecasting.registry.run import list_runs, load_run
from trajair_forecasting.registry.state import plan_runs
from trajair_forecasting.training.runner import train_fitted_model, train_network
from trajair_forecasting.tuning.optuna_search import (
    MAIN_EXPERIMENT,
    optuna_search,
    study_dir_for,
    study_figures_dir,
)
from trajair_forecasting.tuning.search import grid_search
from trajair_forecasting.tuning.spaces import GRIDS, OPTUNA_SPACES, SPACES
from trajair_forecasting.utils.device import DEVICE_PREFERENCES, get_device
from trajair_forecasting.viz.plots import make_figures

Handler = Callable[[argparse.Namespace], int]
"""Function that runs a subcommand and returns the process exit code."""

ACTION_NOTES: dict[str, str] = {
    "start": "",
    "skip": "already completed",
    "resume": "continues from last.pt",
    "conflict": "saved configuration differs; only --force restarts it",
}
"""Explanation printed next to each planned action by ``train --dry-run``."""


def _common_options() -> argparse.ArgumentParser:
    """Build the parent parser of the options shared by the model-running subcommands.

    Returns:
        A parser (without help) defining ``--device``, ``--force`` and ``--dry-run``.
    """
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument(
        "--device",
        choices=DEVICE_PREFERENCES,
        default="auto",
        help="device to use (default: auto = CUDA, then MPS, then CPU)",
    )
    parent.add_argument(
        "--force",
        action="store_true",
        help="restart runs whose saved configuration differs (only when a human asks)",
    )
    parent.add_argument(
        "--dry-run",
        action="store_true",
        help="print what would run, skip or resume, without doing it",
    )
    return parent


def _experiment_option(parser: argparse.ArgumentParser) -> None:
    """Add the required ``--experiment`` option to a subcommand parser.

    Args:
        parser: Subcommand parser.
    """
    parser.add_argument(
        "--experiment", required=True, help="experiment name (configs/experiments/<name>.yaml)"
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of the ``trajair`` command.

    Returns:
        A parser with one sub-parser per subcommand of §4.3; each sub-parser stores its
        handler function in the ``handler`` attribute of the parsed namespace.
    """
    parser = argparse.ArgumentParser(
        prog="trajair",
        description="TrajAir trajectory forecasting: data, training, evaluation and figures.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="command")
    common = _common_options()

    download = subparsers.add_parser(
        "download-data",
        help="download the four TrajAir weeks into data/ and check them",
        description=(
            "Download, unzip and check the four TrajAir weeks in ./data. Weeks that "
            "already pass the scene-count check are not downloaded again."
        ),
    )
    download.set_defaults(handler=_run_download_data)

    prepare = subparsers.add_parser(
        "prepare-data",
        help="build the window cache from configs/data.yaml",
        description=(
            "Build windows, validation split, scalers and the cache data/cache/<fingerprint>/ "
            "(step 1.3). An existing cache with the same fingerprint is reused."
        ),
    )
    prepare.add_argument(
        "--experiment",
        help="build the cache of every data configuration of this experiment "
        "(default: configs/data.yaml alone)",
    )
    prepare.add_argument("--force", action="store_true", help="rebuild even if the cache exists")
    prepare.set_defaults(handler=_run_prepare_data)

    tune = subparsers.add_parser(
        "tune",
        parents=[common],
        help="search hyperparameters of one model on validation",
        description="Grid search or Optuna study of one model; writes configs/models/<model>.yaml"
        " (steps 1.5 and 2.3).",
    )
    tune.add_argument("--model", required=True, help="model name (configs/models/<name>.yaml)")
    tune.add_argument("--trials", type=int, default=20, help="number of Optuna trials (default 20)")
    tune.add_argument(
        "--space",
        choices=sorted(SPACES),
        default="default",
        help="Optuna search space: default (Appendix A) or wide (larger networks, ablations)",
    )
    tune.add_argument(
        "--timeout-min",
        type=float,
        default=None,
        help="stop starting new Optuna trials after this many minutes (default: no limit)",
    )
    tune.add_argument(
        "--experiment", default="main", help="experiment whose data is used (default: main)"
    )
    tune.set_defaults(handler=_run_tune)

    train = subparsers.add_parser(
        "train",
        parents=[common],
        help="train the selected runs of an experiment (start / skip / resume automatically)",
        description=(
            "Train the selected models and seeds of an experiment. Each run starts, is "
            "skipped, resumes or stops on a configuration conflict automatically (§4.5)."
        ),
    )
    _experiment_option(train)
    train.add_argument("--models", nargs="+", help="models to train (default: the experiment's)")
    train.add_argument(
        "--seeds", nargs="+", type=int, help="seeds for the networks (default: the experiment's)"
    )
    train.set_defaults(handler=_run_train)

    evaluate = subparsers.add_parser(
        "evaluate",
        parents=[common],
        help="compute predictions and metrics from the best checkpoints",
        description=(
            "Compute predictions and metrics of an experiment's runs from best.pt (step 1.4). "
            "The test split is refused unless the experiment has test_unlocked: true."
        ),
    )
    _experiment_option(evaluate)
    evaluate.add_argument("--split", choices=("val", "test"), default="val", help="default: val")
    evaluate.add_argument("--models", nargs="+", help="models to evaluate (default: every run)")
    evaluate.set_defaults(handler=_run_evaluate)

    ensemble = subparsers.add_parser(
        "ensemble",
        help="average the predictions of trained runs (configs/ensembles.yaml)",
        description=(
            "Build the ensembles of configs/ensembles.yaml from their members' saved "
            "predictions (step 2.6); nothing is trained or fitted. Members must have been "
            "evaluated on the split first. The test split is refused unless the members' "
            "experiment has test_unlocked: true."
        ),
    )
    ensemble.add_argument("--split", choices=("val", "test"), default="val", help="default: val")
    ensemble.add_argument("--names", nargs="+", help="ensembles to build (default: all)")
    ensemble.add_argument(
        "--dry-run",
        action="store_true",
        help="print each ensemble's members, weights and planned action without writing",
    )
    ensemble.set_defaults(handler=_run_ensemble)

    profile = subparsers.add_parser(
        "profile",
        parents=[common],
        help="measure latency and FLOPs (reference M5 only)",
        description=(
            "Measure the inference latency (CPU; also the accelerator for networks) and the "
            "FLOPs of an experiment's completed runs, and write them to meta.json (step 3.2). "
            "Runs already profiled are skipped unless --force; --dry-run lists what would be "
            "measured. Run on the reference machine only."
        ),
    )
    _experiment_option(profile)
    profile.add_argument("--models", nargs="+", help="models to profile (default: every run)")
    profile.set_defaults(handler=_run_profile)

    aggregate = subparsers.add_parser(
        "aggregate",
        help="write results/*.csv and report/tables/*.tex",
        description="Aggregate an experiment's runs into results and LaTeX tables (step 3.3).",
    )
    _experiment_option(aggregate)
    aggregate.set_defaults(handler=_run_aggregate)

    intervals = subparsers.add_parser(
        "intervals",
        help="95%% intervals by scene bootstrap, paired comparisons and ablation gains",
        description=(
            "Compute the scene-bootstrap 95%% intervals of every candidate of the main tables, "
            "the paired comparisons, and the validation gains of the ablations (step 3.5); "
            "write results/main_intervals.csv, main_comparisons.csv, ablations.csv and their "
            "tables. Reads the saved predictions (local files)."
        ),
    )
    intervals.set_defaults(handler=_run_intervals)

    figures = subparsers.add_parser(
        "figures",
        help="write the report figures",
        description="Produce the report figures of an experiment (step 3.4).",
    )
    _experiment_option(figures)
    figures.set_defaults(handler=_run_figures)
    return parser


def _run_download_data(args: argparse.Namespace) -> int:
    """Run the ``download-data`` subcommand.

    Args:
        args: Parsed command-line arguments (unused).

    Returns:
        0 when every week passes the check, 1 when a download or check fails.
    """
    try:
        download_data()
    except (DataIntegrityError, OSError) as error:
        print(f"trajair download-data: {error}", file=sys.stderr)
        return 1
    return 0


def _data_configs(experiment: str | None) -> list[DataConfig]:
    """Return the distinct data configurations to prepare.

    Args:
        experiment: Experiment name, or ``None`` for ``configs/data.yaml`` alone.

    Returns:
        The data configurations (one per distinct configuration of the experiment's runs).

    Raises:
        ConfigError: If a configuration is invalid.
    """
    if experiment is None:
        return [load_data_config()]
    exp = load_experiment_config(experiment)
    configs: list[DataConfig] = []
    for model in exp.models:
        data = load_run_config(experiment, model, exp.seeds[0]).data
        if data not in configs:
            configs.append(data)
    return configs


def _print_cache_summary(summary: dict) -> None:
    """Print the window counts of a cache, per week and split.

    Args:
        summary: Content of the cache's ``summary.json``.
    """
    windows = summary["windows"]
    weeks = [week for week in windows["train"] if week != "all"]
    print(f"  {'split':<6}" + "".join(f"{week:>10}" for week in [*weeks, "all"]))
    for name in ("train", "val", "test"):
        print(f"  {name:<6}" + "".join(f"{windows[name].get(w, 0):>10,}" for w in [*weeks, "all"]))
    dropped = summary["ground_filter_dropped"]
    total = sum(v["dropped"] for v in dropped.values())
    candidates = sum(v["candidates"] for v in dropped.values())
    validation = summary["validation"]
    shares = ", ".join(f"{w} {v:.1%}" for w, v in validation["window_share"].items())
    print(f"  ground filter: {total:,} of {candidates:,} candidate windows dropped (skip 1)")
    print(
        f"  validation: seed {validation['seed_used']} ({validation['attempts']} draw(s)); "
        f"window share {shares}"
    )


def _run_prepare_data(args: argparse.Namespace) -> int:
    """Run the ``prepare-data`` subcommand.

    Args:
        args: Parsed command-line arguments.

    Returns:
        0 on success, 1 on a configuration or data error.
    """
    try:
        configs = _data_configs(args.experiment)
        for config in configs:
            cache_dir, built = prepare_data(config, force=args.force)
            print(f"{'built' if built else 'OK (cached)'}: {cache_dir}")
            _print_cache_summary(load_json(cache_dir, "summary"))
    except (ConfigError, OSError, ValueError, RuntimeError) as error:
        print(f"trajair prepare-data: {error}", file=sys.stderr)
        return 1
    return 0


def _run_train(args: argparse.Namespace) -> int:
    """Run the ``train`` subcommand.

    Each selected run starts, resumes, is skipped or stops on a configuration conflict (§4.5).
    Physics and classical models are fitted in one go; networks go through the trainer.

    Args:
        args: Parsed command-line arguments.

    Returns:
        0 when every selected run is completed or skipped, 1 otherwise.
    """
    try:
        planned = plan_runs(args.experiment, args.models, args.seeds, force=args.force)
    except ConfigError as error:
        print(f"trajair train: {error}", file=sys.stderr)
        return 1
    if args.dry_run:
        print(f"Dry run for experiment '{args.experiment}' (nothing is trained):")
        for run in planned:
            note = ACTION_NOTES[run.action]
            name = f"{run.experiment}/{run.model}/seed_{run.seed}"
            print(f"  {run.action:<9} {name}" + (f"  ({note})" if note else ""))
        counts = {action: sum(run.action == action for run in planned) for action in ACTION_NOTES}
        summary = ", ".join(f"{count} {action}" for action, count in counts.items() if count)
        print(f"{len(planned)} runs: {summary}")
        return 0

    failures = 0
    for run in planned:
        name = f"{run.experiment}/{run.model}/seed_{run.seed}"
        if run.action == "skip":
            print(f"skip      {name} (already completed)")
            continue
        if run.action == "conflict":
            print(f"conflict  {name}: {ACTION_NOTES['conflict']}", file=sys.stderr)
            failures += 1
            continue
        config = load_run_config(run.experiment, run.model, run.seed)
        if config.model.name not in MODEL_CLASSES:
            print(f"trajair train: {name}: model not implemented yet", file=sys.stderr)
            failures += 1
            continue
        try:
            if config.model.family == "deep":
                record = train_network(config, run.action, get_device(args.device))
            else:
                record = train_fitted_model(config, run.action)
        except (KeyError, ValueError, OSError, RuntimeError, FloatingPointError) as error:
            print(f"failed    {name}: {error}", file=sys.stderr)
            failures += 1
            continue
        meta = record.meta
        print(
            f"completed {name}: validation ADE {meta['best_val_ade']:.3f} km "
            f"({meta['train_time_s']} s)"
        )
    return 1 if failures else 0


def _run_evaluate(args: argparse.Namespace) -> int:
    """Run the ``evaluate`` subcommand on the completed runs of an experiment.

    The test split is refused unless the experiment has ``test_unlocked: true`` (§4.6).

    Args:
        args: Parsed command-line arguments.

    Returns:
        0 when every selected completed run was evaluated, 1 otherwise.
    """
    try:
        experiment = load_experiment_config(args.experiment)
    except ConfigError as error:
        print(f"trajair evaluate: {error}", file=sys.stderr)
        return 1
    if args.split == "test" and not experiment.test_unlocked:
        print(
            f"trajair evaluate: the test set of experiment '{args.experiment}' is locked "
            "(test_unlocked: false). Unlocking is a human decision recorded in Appendix D.",
            file=sys.stderr,
        )
        return 1
    runs = [
        path
        for path in list_runs(args.experiment)
        if not args.models or path.parent.name in args.models
    ]
    if not runs:
        print(
            f"trajair evaluate: no runs found for experiment '{args.experiment}'", file=sys.stderr
        )
        return 1
    failures = 0
    for path in runs:
        record = load_run(path)
        name = f"{args.experiment}/{path.parent.name}/{path.name}"
        if record.status != "completed":
            print(f"skip      {name} (status: {record.status})")
            continue
        try:
            metrics = evaluate_run(record, args.split)
        except (KeyError, ValueError, OSError) as error:
            print(f"failed    {name}: {error}", file=sys.stderr)
            failures += 1
            continue
        overall = metrics["overall"]
        print(
            f"evaluated {name} on {args.split}: ADE {overall['ade']:.3f} km, "
            f"FDE {overall['fde']:.3f} km ({metrics['n_windows']:,} windows)"
        )
    return 1 if failures else 0


def _run_intervals(args: argparse.Namespace) -> int:
    """Run the ``intervals`` subcommand.

    Args:
        args: Parsed command-line arguments (unused).

    Returns:
        0 when the intervals were written, 1 otherwise.
    """
    try:
        written = write_intervals()
    except (ValueError, OSError, KeyError) as error:
        print(f"trajair intervals: {error}", file=sys.stderr)
        return 1
    for path in written:
        print(f"wrote     {path}")
    return 0


def _run_figures(args: argparse.Namespace) -> int:
    """Run the ``figures`` subcommand.

    Args:
        args: Parsed command-line arguments.

    Returns:
        0 when the figures were written, 1 otherwise.
    """
    try:
        load_experiment_config(args.experiment)
        written = make_figures(args.experiment)
    except (ConfigError, ValueError, OSError) as error:
        print(f"trajair figures: {error}", file=sys.stderr)
        return 1
    for path in written:
        print(f"wrote     {path}")
    return 0


def _run_aggregate(args: argparse.Namespace) -> int:
    """Run the ``aggregate`` subcommand.

    Args:
        args: Parsed command-line arguments.

    Returns:
        0 when the results and tables were written, 1 otherwise.
    """
    try:
        load_experiment_config(args.experiment)
        written = aggregate(args.experiment)
    except (ConfigError, ValueError) as error:
        print(f"trajair aggregate: {error}", file=sys.stderr)
        return 1
    for path in written:
        print(f"wrote     {path}")
    return 0


def _run_profile(args: argparse.Namespace) -> int:
    """Run the ``profile`` subcommand on the completed runs of an experiment.

    Args:
        args: Parsed command-line arguments.

    Returns:
        0 when every selected run was profiled, skipped or planned; 1 otherwise.
    """
    try:
        load_experiment_config(args.experiment)
        accelerator = get_device(args.device)
    except (ConfigError, RuntimeError, ValueError) as error:
        print(f"trajair profile: {error}", file=sys.stderr)
        return 1
    runs = [
        p for p in list_runs(args.experiment) if not args.models or p.parent.name in args.models
    ]
    if not runs:
        print(f"trajair profile: no runs found for experiment '{args.experiment}'", file=sys.stderr)
        return 1
    failures = 0
    for path in runs:
        record = load_run(path)
        name = f"{args.experiment}/{path.parent.name}/{path.name}"
        if record.status != "completed":
            print(f"skip      {name} (status: {record.status})")
            continue
        if record.meta.get("profile") and not args.force:
            print(f"skip      {name} (already profiled; --force measures again)")
            continue
        devices = ["cpu"]
        if record.config.model.family == "deep" and accelerator.type != "cpu":
            devices.append(accelerator.type)
        if args.dry_run:
            print(f"profile   {name} on {', '.join(devices)}")
            continue
        try:
            block = profile_run(record, accelerator)
        except (KeyError, ValueError, OSError) as error:
            print(f"failed    {name}: {error}", file=sys.stderr)
            failures += 1
            continue
        largest = max(int(b) for b in block["timed_calls"])
        cells = [
            f"{device} {row['batch_1_ms']:.3f} ms (batch 1), "
            f"{row[f'per_sample_{largest}_ms'] * 1000:.2f} µs/window (batch {largest})"
            for device, row in block["latency_ms"].items()
        ]
        print(f"profiled  {name}: " + "; ".join(cells))
    return 1 if failures else 0


ENSEMBLE_NOTES: dict[str, str] = {
    "build": "",
    "rebuild": "same members; files rewritten with the same content",
    "conflict": "the folder holds other members; use a new name",
    "missing": "a member is not completed or has no predictions for the split",
}
"""Explanation printed next to each planned action by ``ensemble --dry-run``."""


def _run_ensemble(args: argparse.Namespace) -> int:
    """Run the ``ensemble`` subcommand.

    Args:
        args: Parsed command-line arguments.

    Returns:
        0 when every selected ensemble was built (or planned, with ``--dry-run``), 1
        otherwise.
    """
    try:
        specs = load_ensemble_specs(DEFAULT_ENSEMBLES_FILE)
    except ConfigError as error:
        print(f"trajair ensemble: {error}", file=sys.stderr)
        return 1
    known = [spec.name for spec in specs]
    unknown = sorted(set(args.names or []) - set(known))
    if unknown:
        print(f"trajair ensemble: unknown ensembles {unknown}; known: {known}", file=sys.stderr)
        return 1
    selected = [spec for spec in specs if not args.names or spec.name in args.names]
    for experiment_name in sorted({spec.experiment for spec in selected}):
        try:
            experiment = load_experiment_config(experiment_name)
        except ConfigError as error:
            print(f"trajair ensemble: {error}", file=sys.stderr)
            return 1
        if args.split == "test" and not experiment.test_unlocked:
            print(
                f"trajair ensemble: the test set of experiment '{experiment_name}' is locked "
                "(test_unlocked: false). Unlocking is a human decision recorded in Appendix D.",
                file=sys.stderr,
            )
            return 1

    if args.dry_run:
        for spec in selected:
            plan = plan_ensemble(spec, args.split)
            note = ENSEMBLE_NOTES[plan.action]
            print(f"{plan.action:<9} {spec.name}" + (f"  ({note})" if note else ""))
            for label, weight, ready in plan.members:
                print(f"            {label:<26} weight {weight:.4f}{'' if ready else '  MISSING'}")
        return 0

    failures = 0
    for spec in selected:
        try:
            metrics = build_ensemble(spec, args.split)
        except (FileNotFoundError, ValueError) as error:
            print(f"failed    {spec.name}: {error}", file=sys.stderr)
            failures += 1
            continue
        overall, ambiguity = metrics["overall"], metrics["ambiguity"]
        print(
            f"built     {spec.name} on {args.split}: ADE {overall['ade']:.4f} km, "
            f"FDE {overall['fde']:.4f} km ({len(ambiguity['members'])} member runs; "
            f"members' mean ADE {ambiguity['ade_members_km']:.4f} km, "
            f"diversity {ambiguity['diversity_km2']:.4f} km²)"
        )
    return 1 if failures else 0


def _print_tune_plan(model: str, experiment: str = MAIN_EXPERIMENT) -> int:
    """Print what ``tune`` would do for ``model``, without training or writing anything.

    Args:
        model: Model name given to ``tune --model``.
        experiment: Experiment given to ``tune --experiment``.

    Returns:
        0 when the model has a search space, 1 otherwise.
    """
    if experiment == MAIN_EXPERIMENT:
        config_path = DEFAULT_CONFIG_DIR / "models" / f"{model}.yaml"
    else:
        config_path = DEFAULT_CONFIG_DIR / "experiments" / f"{experiment}.yaml"
    figures = f"{study_figures_dir(model, experiment, Path('report') / 'figures')}/*.png"
    if model in GRIDS:
        grid = GRIDS[model]
        n_points = math.prod(len(values) for values in grid.values())
        print(f"Dry run for 'tune --model {model}' (nothing is trained):")
        print(f"  grid search on validation: {n_points} combinations of {sorted(grid)}")
        print(f"  would write the best values to {DEFAULT_CONFIG_DIR / 'models' / f'{model}.yaml'}")
        return 0
    if model in OPTUNA_SPACES:
        storage_path = study_dir_for(model, experiment) / "study.db"
        existing = 0
        if storage_path.exists():
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            study = optuna.load_study(
                study_name=model, storage=f"sqlite:///{storage_path.as_posix()}"
            )
            existing = len(study.trials)
        print(f"Dry run for 'tune --model {model}' (nothing is trained):")
        print(f"  Optuna study {storage_path}: {existing} existing trials (continued, not reset)")
        print("  each run of the command adds --trials new trials (default 20)")
        print(f"  would write the best values to {config_path} and the plots to {figures}")
        return 0
    print(
        f"trajair tune: no search space for '{model}'; "
        f"available: {sorted([*GRIDS, *OPTUNA_SPACES])}",
        file=sys.stderr,
    )
    return 1


def _run_tune(args: argparse.Namespace) -> int:
    """Run the ``tune`` subcommand (grid search or Optuna study on validation).

    Args:
        args: Parsed command-line arguments.

    Returns:
        0 when the search completed, 1 otherwise.
    """
    if args.dry_run:
        return _print_tune_plan(args.model, args.experiment)
    try:
        if args.model in GRIDS:
            result = grid_search(args.model, experiment=args.experiment)
            print(result.table.to_string(index=False))
            print(
                f"best {result.best_params} -> {result.config_path} (table: {result.results_path})"
            )
            return 0
        if args.model in OPTUNA_SPACES:
            result = optuna_search(
                args.model,
                trials=args.trials,
                experiment=args.experiment,
                device=args.device,
                space=args.space,
                timeout_min=args.timeout_min,
            )
            print(
                f"best val ADE {result.best_value:.3f} km {result.best_params} "
                f"-> {result.config_path} (study: {result.storage_path})"
            )
            return 0
        raise KeyError(
            f"no search space for '{args.model}'; available: {sorted([*GRIDS, *OPTUNA_SPACES])}"
        )
    except (ConfigError, KeyError, ValueError, OSError) as error:
        print(f"trajair tune: {error}", file=sys.stderr)
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``trajair`` command-line interface.

    Args:
        argv: Arguments without the program name; defaults to ``sys.argv[1:]``.

    Returns:
        The process exit code of the selected subcommand.
    """
    args = build_parser().parse_args(argv)
    return args.handler(args)

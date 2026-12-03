"""Pre-compute demo predictions and export Plan B standalone HTML animations (Phase 5.3).

Run before the defence so that the Streamlit app starts instantaneously offline and a
self-contained HTML fallback animation exists in case live Python cannot be run::

    uv run python -m demo.prepare --experiment main

The split defaults to ``test`` once the experiment's test set is unlocked, as in the app.
"""

import argparse
from pathlib import Path

import numpy as np

from demo.core import (
    BEST_ENSEMBLE,
    CONFIG_DIR,
    DATA_ROOT,
    DEFAULT_MODELS,
    DEMO_ROOT,
    ENSEMBLES_ROOT,
    RUNS_ROOT,
    SceneKey,
    cache_dir_for,
    compatible_runs,
    default_data_config,
    discover_runs,
    ensemble_available,
    load_all_points,
    load_ensemble_predictions,
    load_predictions,
    load_windows,
    one_run_per_model,
    scene_catalog,
    scene_data,
    test_unlocked,
)
from demo.plots import scene_animation_2d


def export_plan_b_html(
    experiment: str = "main",
    split: str = "val",
    scene_key: SceneKey | None = None,
    aircraft_id: int | None = None,
    output_path: Path | None = None,
    *,
    step_s: int = 2,
    seed: int = 1,
    models: tuple[str, ...] = DEFAULT_MODELS,
    runs_root: Path = RUNS_ROOT,
    ensembles_root: Path = ENSEMBLES_ROOT,
    data_root: Path = DATA_ROOT,
    demo_root: Path = DEMO_ROOT,
    config_dir: Path = CONFIG_DIR,
) -> Path:
    """Export a self-contained animated HTML replay for one scene (Plan B, Phase 5.3).

    Args:
        experiment: Experiment name.
        split: ``val`` or ``test``.
        scene_key: ``(week, source_split, scene)``; defaults to the scene with the most
            simultaneous aircraft and predicted windows.
        aircraft_id: Focused aircraft id; defaults to the aircraft with the most windows.
        output_path: Destination ``.html`` path; defaults to ``data/demo/plan_b_<scene>.html``.
        step_s: Seconds between animation frames.
        seed: Preferred seed per model.
        models: Models drawn (the app's default set: physics, MLP, best ensemble).
        runs_root: Root folder of runs.
        ensembles_root: Root folder of the ensembles.
        data_root: Folder containing the TrajAir data.
        demo_root: Folder where demo caches and Plan B HTMLs are stored.
        config_dir: Configuration folder.

    Returns:
        Path of the written HTML file.
    """
    data_cfg = default_data_config(config_dir)
    cache_dir = cache_dir_for(data_cfg, data_root, data_root / "cache")
    windows = load_windows(cache_dir, split)
    points = load_all_points(data_root, data_cfg.weeks)

    runs, _ = compatible_runs(discover_runs(experiment, runs_root), cache_dir)
    chosen = one_run_per_model(runs, seed=seed)
    predictions: dict[str, np.ndarray] = {}
    for mname, run in chosen.items():
        if mname not in models:
            continue
        pos, _ = load_predictions(run, split, windows, cache_dir, demo_root=demo_root)
        if pos is not None:
            predictions[mname] = pos
    if BEST_ENSEMBLE in models and ensemble_available(
        BEST_ENSEMBLE, experiment, split, ensembles_root
    ):
        pos, _ = load_ensemble_predictions(BEST_ENSEMBLE, split, windows, ensembles_root)
        if pos is not None:
            predictions[BEST_ENSEMBLE] = pos

    if scene_key is None:
        cat = scene_catalog(windows.meta, points).sort_values(
            ["n_predicted", "max_simultaneous", "n_windows"], ascending=False
        )
        top = cat.iloc[0]
        scene_key = (str(top["week"]), str(top["source_split"]), int(top["scene"]))

    sdata = scene_data(windows, points, scene_key)
    if aircraft_id is None:
        aircraft_id = max(sdata.tracks, key=lambda aid: len(sdata.window_times(aid)))

    fig = scene_animation_2d(
        sdata,
        windows,
        aircraft_id,
        predictions,
        obs_len=data_cfg.obs_len,
        step_s=step_s,
    )
    if output_path is None:
        week, src, num = scene_key
        output_path = Path(demo_root) / f"plan_b_{experiment}_{split}_{week}_{src}_{num}.html"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(
        str(output_path),
        include_plotlyjs=True,
        auto_play=False,
        config={"displayModeBar": False},
    )
    return output_path


def prepare_all(
    experiment: str = "main",
    split: str = "val",
    *,
    export_html: bool = True,
    runs_root: Path = RUNS_ROOT,
    data_root: Path = DATA_ROOT,
    demo_root: Path = DEMO_ROOT,
    config_dir: Path = CONFIG_DIR,
) -> dict[str, str]:
    """Pre-compute demo predictions for every completed run and optionally export Plan B.

    Args:
        experiment: Experiment name.
        split: ``val`` or ``test``.
        export_html: Also write a standalone Plan B HTML replay.
        runs_root: Root folder of runs.
        data_root: Data root.
        demo_root: Demo cache root.
        config_dir: Configuration folder.

    Returns:
        Mapping ``{"<model>/seed_<k>": source_or_reason}`` plus ``"plan_b_html"`` if written.
    """
    if split == "test" and not test_unlocked(experiment, config_dir):
        raise PermissionError(
            f"test split is locked for experiment '{experiment}' (test_unlocked: false)"
        )
    data_cfg = default_data_config(config_dir)
    cache_dir = cache_dir_for(data_cfg, data_root, data_root / "cache")
    windows = load_windows(cache_dir, split)
    runs, skipped = compatible_runs(discover_runs(experiment, runs_root), cache_dir)
    report: dict[str, str] = {}
    for run in runs:
        _, source = load_predictions(run, split, windows, cache_dir, demo_root=demo_root)
        report[f"{run.model}/seed_{run.seed}"] = source
    for run in skipped:
        report[f"{run.model}/seed_{run.seed}"] = "incompatible cache"

    if export_html and runs:
        html_path = export_plan_b_html(
            experiment,
            split,
            runs_root=runs_root,
            data_root=data_root,
            demo_root=demo_root,
            config_dir=config_dir,
        )
        report["plan_b_html"] = str(html_path)
    return report


def main() -> int:
    """CLI entry point for demo pre-computation and Plan B export."""
    parser = argparse.ArgumentParser(description="Pre-compute TrajAir demo assets & Plan B HTML.")
    parser.add_argument("--experiment", default="main", help="Experiment name (default: main)")
    parser.add_argument(
        "--split",
        default=None,
        choices=["val", "test"],
        help="Split to prepare (default: test if unlocked, else val)",
    )
    parser.add_argument("--no-html", action="store_true", help="Skip Plan B HTML export")
    args = parser.parse_args()

    split = args.split or ("test" if test_unlocked(args.experiment) else "val")
    result = prepare_all(
        experiment=args.experiment,
        split=split,
        export_html=not args.no_html,
    )
    for key, val in result.items():
        print(f"{key}: {val}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

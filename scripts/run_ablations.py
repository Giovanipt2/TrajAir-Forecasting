"""Staged ablation driver, meant to run unattended overnight (EXECUTION_PLAN Phase 4).

Every training goes through the project CLI (``trajair prepare-data / train / tune``) in a
subprocess, so runs are created, skipped or resumed by the checkpointer exactly as by hand.
Re-running this script after an interruption continues where it stopped.

Stages (rules fixed before running, Appendix D):

0. build the caches of the screening experiments and the set of **common validation
   windows** (ids present in every cache: in practice, the windows valid for 60 s);
1. screening, one factor at a time with the main hyperparameters: ``abl_hist30``,
   ``abl_hist60``, ``abl_neighbor``, ``abl_noise_{1,2,3}`` (networks only), ``abl_wind``;
2. per model, combination of the winners (``abl_combo_<model>``, only if 2+ factors won);
3. per network, "rich" configuration (the combination plus history and neighbour even if
   they did not win; history at the winning length, else 60 s): first with the main
   hyperparameters (``abl_rich_<model>``, if not already run), then re-tuned with the
   wide Optuna space (``abl_tuned_<model>``) and trained with 3 seeds.

A variant **helps** a model when, on the common windows, its mean validation ADE is at
least :data:`THRESHOLD_KM` lower than the reference (main) and, for networks, the gain is
larger than both seed standard deviations. Within a family, the best helping level wins.
LightGBM runs on the CPU in parallel with the networks (MPS), is not re-tuned (too slow on
one thread) and has no noise ablation (a training hook of the networks); its reference is
``abl_ref``, the main configuration re-fitted, because main's LightGBM predictions are not
kept locally.

**The main experiment is never touched:** the script refuses to run ``main``, never passes
``--force``, and checks after every command that the SHA-256 of every protected file
(:data:`PROTECTED`) is unchanged; on any change it stops everything.

Outputs (generated, never edited by hand): ``runs/ablations/log.txt``,
``runs/ablations/commands/*.log``, ``runs/ablations/decisions.json``,
``runs/ablations/summary.csv`` and ``runs/ablations/summary.md``.

Usage::

    caffeinate -dimsu uv run python scripts/run_ablations.py

Testing options: ``--forced-decisions all`` (every family's best level wins, to exercise
stages 2-3), ``--trials`` and ``--timeout-scale``.
"""

import argparse
import hashlib
import json
import sqlite3
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from trajair_forecasting.config import load_experiment_config, load_run_config
from trajair_forecasting.data.cache import DEFAULT_CACHE_ROOT, data_fingerprint
from trajair_forecasting.evaluation.common import common_window_ids, metrics_on_windows

CONFIG_DIR = Path("configs")
EXPERIMENTS_DIR = CONFIG_DIR / "experiments"
RUNS_ROOT = Path("runs")
OUT_DIR = RUNS_ROOT / "ablations"
TRAJAIR = Path(sys.executable).parent / "trajair"

LIGHTGBM = "lightgbm"
NETWORKS: tuple[str, ...] = ("mlp", "gru", "transformer")
TUNE_ORDER: tuple[str, ...] = ("transformer", "gru", "mlp")
"""Order of the stage-3 re-tunings (the user's main interest first)."""

THRESHOLD_KM = 0.005
"""Minimum gain of mean validation ADE (km, common windows) for a variant to help."""

TUNE_TRIALS = 25
"""Maximum Optuna trials per re-tuning study."""

TUNE_TIMEOUT_MIN: dict[str, float] = {"transformer": 60.0, "gru": 60.0, "mlp": 15.0}
"""Time limit of each re-tuning study (new trials stop starting after it)."""

RICH_HISTORY = 60
"""History length of the rich configuration when no history level won."""

PROTECTED: tuple[Path, ...] = (
    RUNS_ROOT / "main",
    RUNS_ROOT / "optuna_mlp",
    RUNS_ROOT / "optuna_gru",
    RUNS_ROOT / "optuna_transformer",
    RUNS_ROOT / "optuna_lightgbm",
    CONFIG_DIR / "models",
    CONFIG_DIR / "data.yaml",
    EXPERIMENTS_DIR / "main.yaml",
)
"""Files of the main experiment that must stay byte-identical."""


@dataclass(frozen=True)
class Screen:
    """One screening experiment.

    Attributes:
        experiment: Experiment name (``configs/experiments/<name>.yaml``).
        family: Factor family (``hist``, ``neighbor``, ``noise``, ``wind``).
        level: Level of the factor within its family.
    """

    experiment: str
    family: str
    level: str


SCREENING: tuple[Screen, ...] = (
    Screen("abl_hist30", "hist", "30"),
    Screen("abl_hist60", "hist", "60"),
    Screen("abl_neighbor", "neighbor", "on"),
    Screen("abl_noise_1", "noise", "1"),
    Screen("abl_noise_2", "noise", "2"),
    Screen("abl_noise_3", "noise", "3"),
    Screen("abl_wind", "wind", "removed"),
)
"""Stage-1 experiments, in running order (most important question first)."""

FAMILIES: tuple[str, ...] = ("hist", "neighbor", "noise", "wind")


@dataclass(frozen=True)
class Score:
    """Validation scores of one (experiment, model) over its completed seeds.

    Attributes:
        runs: Number of completed runs with predictions.
        ade: Mean ADE on the run's own windows (km).
        fde: Mean FDE on the run's own windows (km).
        ade_common: Mean ADE on the common windows (km).
        ade_common_std: Standard deviation of the per-seed common-window ADE (0 for 1 run).
        fde_common: Mean FDE on the common windows (km).
        n_common: Common windows actually scored (per run).
    """

    runs: int
    ade: float
    fde: float
    ade_common: float
    ade_common_std: float
    fde_common: float
    n_common: int


class Driver:
    """State and steps of one overnight session."""

    def __init__(self, forced_decisions: str, trials: int, timeout_scale: float) -> None:
        """Prepare the output folder, the log and the integrity snapshot.

        Args:
            forced_decisions: ``none`` (apply the rule) or ``all`` (every family's best
                level wins; for testing the later stages).
            trials: Maximum Optuna trials per re-tuning study.
            timeout_scale: Factor applied to the re-tuning time limits.
        """
        self.forced = forced_decisions
        self.trials = trials
        self.timeout_scale = timeout_scale
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "commands").mkdir(exist_ok=True)
        self.lock = threading.Lock()
        self.cache_lock = threading.Lock()
        self.summary_lock = threading.Lock()
        self.stop = threading.Event()
        self.failures: list[str] = []
        self.scores: dict[tuple[str, int], dict[str, float]] = {}
        self.common_ids: np.ndarray | None = None
        self.decisions: dict[str, Any] = {}
        self.cache_stats: dict[str, dict[str, int]] = {}
        self.command_count = 0
        self.snapshot = protected_snapshot()
        self.log(f"protected files snapshot: {len(self.snapshot)} files")

    # ------------------------------------------------------------------ logging and commands

    def log(self, message: str) -> None:
        """Print a timestamped line and append it to ``log.txt``."""
        line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {message}"
        with self.lock:
            print(line, flush=True)
            with (OUT_DIR / "log.txt").open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    def run(self, args: list[str], tag: str) -> bool:
        """Run one CLI command in a subprocess, then check the protected files.

        Args:
            args: Arguments after ``trajair``.
            tag: Short label for the command's log file.

        Returns:
            Whether the command succeeded.
        """
        if self.stop.is_set():
            return False
        if "--force" in args or ("--experiment" in args and "main" in args):
            raise RuntimeError(f"refusing a command that could touch main: {args}")
        with self.lock:
            self.command_count += 1
            number = self.command_count
        log_path = OUT_DIR / "commands" / f"{number:03d}_{tag}.log"
        self.log(f"[{number:03d}] start: trajair {' '.join(args)}")
        started = time.perf_counter()
        with log_path.open("w", encoding="utf-8") as handle:
            code = subprocess.run(
                [str(TRAJAIR), *args], stdout=handle, stderr=subprocess.STDOUT, check=False
            ).returncode
        minutes = (time.perf_counter() - started) / 60
        status = "ok" if code == 0 else f"FAILED (exit {code}, see {log_path})"
        self.log(f"[{number:03d}] {status} after {minutes:.1f} min")
        if code != 0:
            self.failures.append(f"trajair {' '.join(args)}")
        self.check_integrity()
        return code == 0

    def check_integrity(self) -> None:
        """Stop everything if a protected file of the main experiment changed."""
        current = protected_snapshot()
        if current != self.snapshot:
            changed = sorted(
                path
                for path in set(current) | set(self.snapshot)
                if current.get(path) != self.snapshot.get(path)
            )
            self.log(f"INTEGRITY ALERT: protected files changed {changed[:10]}; stopping")
            self.stop.set()

    # ------------------------------------------------------------------ data and scores

    def cache_dir(self, experiment: str, model: str) -> Path:
        """Return the cache folder of an experiment's data configuration."""
        data = load_run_config(experiment, model, 1, CONFIG_DIR).data
        return DEFAULT_CACHE_ROOT / data_fingerprint(data)

    def prepare(self, experiment: str) -> bool:
        """Build an experiment's cache (serialised: two queues may need the same one)."""
        with self.cache_lock:
            return self.run(["prepare-data", "--experiment", experiment], f"prepare_{experiment}")

    def score(self, experiment: str, model: str) -> Score | None:
        """Score the completed runs of ``(experiment, model)``, or ``None`` if there are none."""
        assert self.common_ids is not None
        rows = []
        for run_dir in sorted((RUNS_ROOT / experiment / model).glob("seed_*")):
            meta_path = run_dir / "meta.json"
            predictions = run_dir / "predictions" / "val.parquet"
            if not meta_path.is_file() or not predictions.is_file():
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("status") != "completed":
                continue
            key = (str(run_dir), predictions.stat().st_mtime_ns)
            if key not in self.scores:
                own = json.loads((run_dir / "eval" / "val" / "metrics.json").read_text())
                common = metrics_on_windows(run_dir, self.common_ids)
                self.scores[key] = {
                    "ade": own["overall"]["ade"],
                    "fde": own["overall"]["fde"],
                    "ade_common": common["ade"],
                    "fde_common": common["fde"],
                    "n_common": common["n_windows"],
                }
            rows.append(self.scores[key])
        if not rows:
            return None
        table = pd.DataFrame(rows)
        return Score(
            runs=len(table),
            ade=float(table["ade"].mean()),
            fde=float(table["fde"].mean()),
            ade_common=float(table["ade_common"].mean()),
            ade_common_std=float(table["ade_common"].std(ddof=1)) if len(table) > 1 else 0.0,
            fde_common=float(table["fde_common"].mean()),
            n_common=int(table["n_common"].min()),
        )

    @staticmethod
    def reference(model: str) -> str:
        """Experiment holding a model's main-configuration runs."""
        return "abl_ref" if model == LIGHTGBM else "main"

    def helps(self, base: Score, variant: Score, model: str) -> tuple[bool, float]:
        """Apply the pre-registered rule; return (helps, gain in km)."""
        gain = base.ade_common - variant.ade_common
        if gain < THRESHOLD_KM:
            return False, gain
        if model in NETWORKS and min(base.runs, variant.runs) > 1:
            return gain > max(base.ade_common_std, variant.ade_common_std), gain
        return True, gain

    # ------------------------------------------------------------------ decisions

    def decide(self, model: str) -> dict[str, Any]:
        """Choose, per family, the winning screening experiment of a model."""
        base = self.score(self.reference(model), model)
        decision: dict[str, Any] = {"reference": self.reference(model), "families": {}}
        if base is None:
            self.log(f"{model}: no reference score; no factor can win")
            decision["winners"] = []
            return decision
        winners = []
        for family in FAMILIES:
            candidates = []
            for screen in SCREENING:
                if screen.family != family or model not in experiment_models(screen.experiment):
                    continue
                variant = self.score(screen.experiment, model)
                if variant is None:
                    continue
                passes, gain = self.helps(base, variant, model)
                candidates.append(
                    {
                        "experiment": screen.experiment,
                        "level": screen.level,
                        "ade_common": variant.ade_common,
                        "std": variant.ade_common_std,
                        "gain_km": gain,
                        "helps": passes,
                    }
                )
            eligible = [c for c in candidates if c["helps"] or self.forced == "all"]
            chosen = min(eligible, key=lambda c: c["ade_common"]) if eligible else None
            decision["families"][family] = {
                "candidates": candidates,
                "chosen": chosen["experiment"] if chosen else None,
            }
            if chosen:
                winners.append(chosen["experiment"])
        decision["winners"] = winners
        self.log(f"{model}: winners {winners or 'none'} (forced={self.forced})")
        return decision

    def write_generated(
        self, name: str, model: str, overrides: dict[str, Any], comment: str
    ) -> None:
        """Write a generated single-model experiment file, unless it already exists."""
        path = EXPERIMENTS_DIR / f"{name}.yaml"
        if path.exists():
            self.log(f"{path} exists; kept as is (resume)")
            return
        content = {
            "name": name,
            "models": [model],
            "seeds": [1, 2, 3],
            "test_unlocked": False,
            "overrides": overrides,
        }
        header = f"# Generated by scripts/run_ablations.py: {comment}\n"
        path.write_text(header + yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
        self.log(f"wrote {path}: {overrides}")

    # ------------------------------------------------------------------ queues

    def train(self, experiment: str, models: list[str]) -> bool:
        """Train (and evaluate on validation) some models of an experiment."""
        ok = self.run(
            ["train", "--experiment", experiment, "--models", *models],
            f"train_{experiment}_{'-'.join(models)}",
        )
        self.update_summary()
        return ok

    def cpu_queue(self) -> None:
        """LightGBM: reference, screening, then its combination."""
        try:
            self.train("abl_ref", [LIGHTGBM])
            for screen in SCREENING:
                if LIGHTGBM in experiment_models(screen.experiment):
                    self.train(screen.experiment, [LIGHTGBM])
            self.stage2(LIGHTGBM)
        except Exception as error:  # keep the other queue running
            self.log(f"CPU queue error: {error!r}")
            self.failures.append(f"cpu queue: {error!r}")

    def gpu_queue(self) -> None:
        """Networks: screening, combinations, then rich and re-tuned configurations."""
        try:
            for screen in SCREENING:
                nets = [m for m in NETWORKS if m in experiment_models(screen.experiment)]
                self.train(screen.experiment, nets)
            for model in NETWORKS:
                self.stage2(model)
            for model in TUNE_ORDER:
                self.stage3(model)
        except Exception as error:
            self.log(f"GPU queue error: {error!r}")
            self.failures.append(f"gpu queue: {error!r}")

    def stage2(self, model: str) -> None:
        """Combine a model's winners; run the combination if 2+ factors won."""
        if self.stop.is_set():
            return
        decision = self.decide(model)
        winners = decision["winners"]
        overrides = merged_overrides(winners)
        if len(winners) >= 2:
            name = f"abl_combo_{model}"
            self.write_generated(name, model, overrides, f"stage 2, winners {winners}")
            if self.prepare(name):
                self.train(name, [model])
            decision["combo"] = name
        else:
            decision["combo"] = winners[0] if winners else self.reference(model)
        decision["combo_overrides"] = overrides
        with self.lock:
            self.decisions[model] = decision
        self.update_summary()

    def stage3(self, model: str) -> None:
        """Rich configuration with main hyperparameters, then re-tuned (networks only)."""
        if self.stop.is_set():
            return
        decision = self.decisions[model]
        overrides = dict(decision["combo_overrides"])
        hist_choice = decision["families"].get("hist", {}).get("chosen")
        if hist_choice is None:
            overrides["data.obs_len"] = RICH_HISTORY
        overrides["data.neighbor_features"] = True
        decision["rich_overrides"] = overrides

        same = existing_experiment_with(model, overrides)
        if same is None:
            same = f"abl_rich_{model}"
            self.write_generated(same, model, overrides, "stage 3, rich data, main hyperparameters")
            if self.prepare(same):
                self.train(same, [model])
        decision["rich"] = same

        tuned = f"abl_tuned_{model}"
        self.write_generated(tuned, model, overrides, "stage 3, rich data, re-tuned (wide space)")
        decision["tuned"] = tuned
        if not self.prepare(tuned):
            return
        if not is_tuned(tuned):
            remaining = self.trials - finished_trials(tuned, model)
            timeout = TUNE_TIMEOUT_MIN[model] * self.timeout_scale
            if remaining > 0:
                self.run(
                    [
                        "tune",
                        "--model",
                        model,
                        "--experiment",
                        tuned,
                        "--space",
                        "wide",
                        "--trials",
                        str(remaining),
                        "--timeout-min",
                        f"{timeout:.2f}",
                    ],
                    f"tune_{tuned}",
                )
        if is_tuned(tuned):
            self.train(tuned, [model])
        else:
            self.log(f"{tuned}: tuning did not finish; final runs skipped")
        self.update_summary()

    # ------------------------------------------------------------------ summary

    def update_summary(self) -> None:
        """Rewrite ``summary.csv``, ``summary.md`` and ``decisions.json`` (one writer at a time)."""
        if self.common_ids is None:
            return
        with self.summary_lock:
            self._write_summary()

    def _write_summary(self) -> None:
        """Body of :meth:`update_summary`."""
        assert self.common_ids is not None
        with self.lock:
            decisions = json.loads(json.dumps(self.decisions, default=str))
        rows = []
        for stage, experiment, models in summary_plan(decisions):
            for model in models:
                try:
                    score = self.score(experiment, model)
                except Exception as error:  # a broken run must not stop the night
                    self.log(f"scoring {experiment}/{model} failed: {error!r}")
                    continue
                if score is None:
                    continue
                base = self.score(self.reference(model), model)
                gain = base.ade_common - score.ade_common if base else float("nan")
                rows.append(
                    {
                        "stage": stage,
                        "experiment": experiment,
                        "model": model,
                        "runs": score.runs,
                        "ade_own": round(score.ade, 4),
                        "fde_own": round(score.fde, 4),
                        "ade_common": round(score.ade_common, 4),
                        "ade_common_std": round(score.ade_common_std, 4),
                        "fde_common": round(score.fde_common, 4),
                        "gain_vs_main_km": round(gain, 4),
                        "n_common": score.n_common,
                    }
                )
        table = pd.DataFrame(rows)
        table.to_csv(OUT_DIR / "summary.csv", index=False)
        (OUT_DIR / "decisions.json").write_text(
            json.dumps(
                {
                    "threshold_km": THRESHOLD_KM,
                    "forced_decisions": self.forced,
                    "n_common_windows": int(len(self.common_ids)),
                    "cache_stats": self.cache_stats,
                    "models": decisions,
                    "failures": self.failures,
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        lines = [
            "# Ablations: validation summary (generated by scripts/run_ablations.py)",
            "",
            f"Updated {datetime.now().strftime('%Y-%m-%d %H:%M')}. Common windows: "
            f"{len(self.common_ids)}. Rule: gain >= {THRESHOLD_KM} km on the common windows "
            "(and > both seed std for networks). `gain_vs_main_km` > 0 means better than main.",
            "",
        ]
        if not table.empty:
            for model in [LIGHTGBM, *NETWORKS]:
                part = table[table["model"] == model].drop(columns="model")
                if part.empty:
                    continue
                lines += [f"## {model}", "", markdown_table(part), ""]
        if self.failures:
            lines += ["## Failures", "", *[f"- {item}" for item in self.failures], ""]
        (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    # ------------------------------------------------------------------ session

    def stage0(self) -> None:
        """Build the screening caches and the common validation windows."""
        for screen in SCREENING:
            if screen.family in ("hist", "neighbor", "wind"):
                self.prepare(screen.experiment)
        caches = {"main": self.cache_dir("main", "mlp")}
        for screen in SCREENING:
            caches[screen.experiment] = self.cache_dir(screen.experiment, "mlp")
        for name, cache in caches.items():
            summary = json.loads((cache / "summary.json").read_text(encoding="utf-8"))
            self.cache_stats[name] = {
                split: int(summary["shapes"][split]["X"][0]) for split in ("train", "val")
            }
        self.common_ids = common_window_ids(sorted(set(caches.values())))
        self.log(f"cache sizes {self.cache_stats}; common val windows {len(self.common_ids)}")

    def session(self) -> int:
        """Run every stage; return the process exit code."""
        self.log("=== ablation session starts ===")
        self.stage0()
        if self.stop.is_set():
            return 2
        queues = [
            threading.Thread(target=self.cpu_queue, name="cpu"),
            threading.Thread(target=self.gpu_queue, name="gpu"),
        ]
        for queue in queues:
            queue.start()
        for queue in queues:
            queue.join()
        self.update_summary()
        self.check_integrity()
        reference = self.score("abl_ref", LIGHTGBM)
        if reference is not None:
            self.log(f"abl_ref LightGBM own-window ADE {reference.ade:.4f} (main: 0.640)")
        self.log(
            f"=== session ends: {len(self.failures)} failure(s); integrity "
            f"{'ALERT' if self.stop.is_set() else 'ok'} ==="
        )
        return 2 if self.stop.is_set() else (1 if self.failures else 0)


# ---------------------------------------------------------------------- helpers


def markdown_table(table: pd.DataFrame) -> str:
    """Render a small table as GitHub markdown (without extra dependencies)."""
    header = "| " + " | ".join(str(c) for c in table.columns) + " |"
    rule = "| " + " | ".join("---" for _ in table.columns) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def protected_snapshot() -> dict[str, str]:
    """Return SHA-256 per protected file (hidden files such as ``.DS_Store`` skipped)."""
    digests = {}
    for root in PROTECTED:
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        for path in files:
            if any(part.startswith(".") for part in path.parts):
                continue
            digests[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def experiment_models(experiment: str) -> list[str]:
    """Return the models listed by an experiment."""
    return list(load_experiment_config(experiment, CONFIG_DIR).models)


def experiment_overrides(experiment: str) -> dict[str, Any]:
    """Return an experiment's overrides (``main`` has none)."""
    return dict(load_experiment_config(experiment, CONFIG_DIR).overrides)


def merged_overrides(experiments: list[str]) -> dict[str, Any]:
    """Merge the overrides of several screening experiments."""
    merged: dict[str, Any] = {}
    for experiment in experiments:
        merged.update(experiment_overrides(experiment))
    return merged


def existing_experiment_with(model: str, overrides: dict[str, Any]) -> str | None:
    """Return an already-defined experiment of ``model`` with exactly these overrides."""
    for path in sorted(EXPERIMENTS_DIR.glob("abl_*.yaml")):
        name = path.stem
        if name.startswith(("abl_tuned_", "abl_ref")):
            continue
        if model in experiment_models(name) and experiment_overrides(name) == overrides:
            return name
    return None


def is_tuned(experiment: str) -> bool:
    """Whether ``trajair tune`` already wrote its best values into the experiment file."""
    return any(key.startswith("model.params.") for key in experiment_overrides(experiment))


def finished_trials(experiment: str, model: str) -> int:
    """Count the finished (complete or pruned) trials of an ablation study."""
    path = RUNS_ROOT / experiment / f"optuna_{model}" / "study.db"
    if not path.is_file():
        return 0
    with sqlite3.connect(path) as db:
        (count,) = db.execute(
            "SELECT COUNT(*) FROM trials WHERE state IN ('COMPLETE', 'PRUNED')"
        ).fetchone()
    return int(count)


def summary_plan(decisions: dict[str, Any]) -> list[tuple[str, str, list[str]]]:
    """List (stage, experiment, models) rows of the summary, in reading order."""
    plan: list[tuple[str, str, list[str]]] = [
        ("reference", "main", list(NETWORKS)),
        ("reference", "abl_ref", [LIGHTGBM]),
    ]
    plan += [("1", s.experiment, experiment_models(s.experiment)) for s in SCREENING]
    for model, decision in decisions.items():
        if str(decision.get("combo", "")).startswith("abl_combo_"):
            plan.append(("2", decision["combo"], [model]))
        if str(decision.get("rich", "")).startswith("abl_rich_"):
            plan.append(("3 (main hparams)", decision["rich"], [model]))
        if decision.get("tuned"):
            plan.append(("3 (re-tuned)", decision["tuned"], [model]))
    return plan


def main() -> int:
    """Parse the options and run the session."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--forced-decisions", choices=("none", "all"), default="none")
    parser.add_argument("--trials", type=int, default=TUNE_TRIALS)
    parser.add_argument("--timeout-scale", type=float, default=1.0)
    args = parser.parse_args()
    return Driver(args.forced_decisions, args.trials, args.timeout_scale).session()


if __name__ == "__main__":
    sys.exit(main())

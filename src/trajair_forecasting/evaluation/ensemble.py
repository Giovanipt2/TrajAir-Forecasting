"""Ensembles of already-trained runs (EXECUTION_PLAN step 2.6, PROJECT_PLAN §4.2).

An ensemble averages the predicted positions of completed runs; nothing is trained or fitted:

- **members** are runs of one experiment, listed per model with their seeds in
  ``configs/ensembles.yaml`` (the file's default experiment, ``main``, unless the ensemble
  names another one, e.g. ``abl_wind`` for the ensemble of the wind-free runs);
- **weights** are equal per model family: the seeds of a model are averaged first, so a
  network with three seeds weighs as much as LightGBM's single run;
- **no weight is learned on validation**, so an ensemble's validation score is as honest as
  a single model's, and the members are fixed before looking at any ensemble result.

The ensemble folder ``runs/ensembles/<name>/`` mirrors a run folder: ``meta.json`` (members,
weights, summed cost), ``eval/<split>/metrics.json`` (the run schema of §4.4 plus an
``ambiguity`` block) and ``predictions/<split>.parquet`` (git-ignored). It is derived data:
building it again from the same members gives the same files, while a different member list
under an existing name is refused (a new composition needs a new name).

**Ambiguity decomposition** (Krogh & Vedelsby, 1995). For the squared distance and weights
``w_m`` summing to one, with ``f̄ = Σ w_m f_m`` the ensemble prediction and ``y`` the truth:

    ‖f̄ − y‖² = Σ w_m ‖f_m − y‖² − Σ w_m ‖f_m − f̄‖²

averaged over windows and horizons: the ensemble's error is the members' average error minus
their **diversity**. It is exact for squared errors; the ADE (a mean of distances, not
squared) follows the same direction without the exact identity, so both are reported.
"""

import io
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from trajair_forecasting.config import DEFAULT_CONFIG_DIR, ConfigError
from trajair_forecasting.data.cache import DEFAULT_CACHE_ROOT, load_window_set
from trajair_forecasting.evaluation.evaluate import compute_metrics, positions_table
from trajair_forecasting.evaluation.metrics import positions_from_table
from trajair_forecasting.registry.run import DEFAULT_RUNS_ROOT, run_dir_for
from trajair_forecasting.utils.env import git_info
from trajair_forecasting.utils.io import atomic_write_bytes, atomic_write_json

DEFAULT_ENSEMBLES_FILE: Path = DEFAULT_CONFIG_DIR / "ensembles.yaml"
"""The ensemble definitions."""

DEFAULT_ENSEMBLES_ROOT: Path = DEFAULT_RUNS_ROOT / "ensembles"
"""Root folder of the ensemble folders."""

ENSEMBLE_CHECKPOINT = "ensemble"
"""Value of ``checkpoint`` in an ensemble's ``metrics.json``."""

WEIGHTING = "equal per model; the seeds of a model are averaged first"
"""How the members are weighted (recorded in ``meta.json``)."""

_NAME_PATTERN = re.compile(r"^[a-z0-9_]+$")


@dataclass(frozen=True)
class EnsembleSpec:
    """Definition of one ensemble.

    Attributes:
        name: Ensemble name (folder ``runs/ensembles/<name>/``).
        experiment: Experiment whose runs are the members.
        members: ``(model, seeds)`` pairs, in the order of the definition file.
    """

    name: str
    experiment: str
    members: tuple[tuple[str, tuple[int, ...]], ...]

    def weighted_runs(self) -> list[tuple[str, int, float]]:
        """List the member runs with their weights (equal per model, then per seed).

        Returns:
            ``(model, seed, weight)`` triples; the weights sum to one.
        """
        n_models = len(self.members)
        return [
            (model, seed, 1.0 / (n_models * len(seeds)))
            for model, seeds in self.members
            for seed in seeds
        ]


def load_ensemble_specs(path: Path = DEFAULT_ENSEMBLES_FILE) -> list[EnsembleSpec]:
    """Read and validate the ensemble definitions.

    The file has two keys: ``experiment`` (the members' default experiment) and
    ``ensembles``, a mapping ``name -> {model: [seeds]}``. An ensemble whose members belong
    to another experiment is written ``name -> {experiment: <name>, members: {model:
    [seeds]}}``.

    Args:
        path: Definition file.

    Returns:
        The ensembles, in file order.

    Raises:
        ConfigError: If the file is missing or malformed: unknown keys, an invalid name or
            experiment, an empty member list, invalid or repeated seeds, or fewer than two
            member runs.
    """
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"ensemble definitions not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != {"experiment", "ensembles"}:
        raise ConfigError(f"{path}: expected exactly the keys 'experiment' and 'ensembles'")
    experiment, ensembles = raw["experiment"], raw["ensembles"]
    if not isinstance(experiment, str) or not experiment:
        raise ConfigError(f"{path}: 'experiment' must be a non-empty string")
    if not isinstance(ensembles, dict) or not ensembles:
        raise ConfigError(f"{path}: 'ensembles' must be a non-empty mapping")
    specs = []
    for name, entry in ensembles.items():
        own_experiment, members = experiment, entry
        if isinstance(entry, dict) and set(entry) == {"experiment", "members"}:
            own_experiment, members = entry["experiment"], entry["members"]
            if not isinstance(own_experiment, str) or not own_experiment:
                raise ConfigError(
                    f"{path}: ensemble '{name}': 'experiment' must be a non-empty string"
                )
        specs.append(_parse_spec(path, name, members, own_experiment))
    return specs


def _parse_spec(path: Path, name: Any, members: Any, experiment: str) -> EnsembleSpec:
    """Validate one ensemble definition.

    Args:
        path: Definition file (for error messages).
        name: Ensemble name.
        members: Mapping ``model -> [seeds]``.
        experiment: The members' experiment.

    Returns:
        The ensemble.

    Raises:
        ConfigError: If the definition is invalid.
    """
    if not isinstance(name, str) or not _NAME_PATTERN.match(name):
        raise ConfigError(f"{path}: ensemble name {name!r} must match {_NAME_PATTERN.pattern}")
    if not isinstance(members, dict) or not members:
        raise ConfigError(f"{path}: ensemble '{name}' needs a mapping model -> [seeds]")
    parsed: list[tuple[str, tuple[int, ...]]] = []
    for model, seeds in members.items():
        valid = (
            isinstance(seeds, list)
            and seeds
            and all(isinstance(s, int) and not isinstance(s, bool) and s > 0 for s in seeds)
            and len(set(seeds)) == len(seeds)
        )
        if not isinstance(model, str) or not valid:
            raise ConfigError(
                f"{path}: ensemble '{name}', model {model!r}: seeds must be a non-empty list "
                "of distinct positive integers"
            )
        parsed.append((model, tuple(seeds)))
    if sum(len(seeds) for _, seeds in parsed) < 2:
        raise ConfigError(f"{path}: ensemble '{name}' needs at least two member runs")
    return EnsembleSpec(name=name, experiment=experiment, members=tuple(parsed))


def combine(predictions: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted average of member predictions.

    Args:
        predictions: Member predictions ``(M, N, T, 3)``.
        weights: Member weights ``(M,)``, summing to one.

    Returns:
        The ensemble prediction ``(N, T, 3)``.
    """
    return np.tensordot(np.asarray(weights, dtype=np.float64), predictions, axes=1)


def ambiguity_decomposition(
    predictions: np.ndarray, weights: np.ndarray, truth: np.ndarray
) -> dict[str, float]:
    """Split the ensemble's squared error into the members' error and their diversity.

    Args:
        predictions: Member predictions ``(M, N, T, 3)`` in km.
        weights: Member weights ``(M,)``, summing to one.
        truth: True positions ``(N, T, 3)`` in km.

    Returns:
        ``mse_members_km2`` (weighted mean of the members' mean squared distance),
        ``diversity_km2`` (weighted mean squared distance between members and ensemble),
        ``mse_ensemble_km2`` (equal to the first minus the second), ``ade_members_km``
        (weighted mean of the members' ADE) and ``ade_ensemble_km``.
    """
    weights = np.asarray(weights, dtype=np.float64)
    ensemble = combine(predictions, weights)
    member_sq = ((predictions - truth) ** 2).sum(axis=-1)  # (M, N, T)
    spread_sq = ((predictions - ensemble) ** 2).sum(axis=-1)
    member_ade = np.sqrt(member_sq).mean(axis=(1, 2))
    return {
        "mse_members_km2": float(weights @ member_sq.mean(axis=(1, 2))),
        "diversity_km2": float(weights @ spread_sq.mean(axis=(1, 2))),
        "mse_ensemble_km2": float(((ensemble - truth) ** 2).sum(axis=-1).mean()),
        "ade_members_km": float(weights @ member_ade),
        "ade_ensemble_km": float(np.linalg.norm(ensemble - truth, axis=-1).mean()),
    }


@dataclass(frozen=True)
class EnsemblePlan:
    """What building an ensemble on a split would do (for ``--dry-run``).

    Attributes:
        action: ``build`` (new folder), ``rebuild`` (same members, files rewritten),
            ``conflict`` (the folder holds other members) or ``missing`` (a member is not
            completed or has no predictions for the split).
        members: ``(run label, weight, ready)`` per member run.
    """

    action: str
    members: list[tuple[str, float, bool]]


def plan_ensemble(
    spec: EnsembleSpec,
    split: str,
    runs_root: Path = DEFAULT_RUNS_ROOT,
    ensembles_root: Path = DEFAULT_ENSEMBLES_ROOT,
) -> EnsemblePlan:
    """Describe, without writing anything, what :func:`build_ensemble` would do.

    Args:
        spec: The ensemble.
        split: ``val`` or ``test``.
        runs_root: Root folder of the runs.
        ensembles_root: Root folder of the ensembles.

    Returns:
        The planned action and the readiness of each member.
    """
    members = []
    for model, seed, weight in spec.weighted_runs():
        run_dir = run_dir_for(spec.experiment, model, seed, runs_root)
        ready = (
            (run_dir / "meta.json").is_file()
            and (run_dir / "predictions" / f"{split}.parquet").is_file()
            and _read_meta(run_dir).get("status") == "completed"
        )
        members.append((_label(spec.experiment, model, seed), weight, ready))
    if not all(ready for _, _, ready in members):
        action = "missing"
    else:
        meta_path = Path(ensembles_root) / spec.name / "meta.json"
        if not meta_path.is_file():
            action = "build"
        else:
            stored = json.loads(meta_path.read_text(encoding="utf-8"))["members"]
            action = "rebuild" if stored == _member_records(spec, runs_root) else "conflict"
    return EnsemblePlan(action=action, members=members)


def build_ensemble(
    spec: EnsembleSpec,
    split: str,
    runs_root: Path = DEFAULT_RUNS_ROOT,
    ensembles_root: Path = DEFAULT_ENSEMBLES_ROOT,
    cache_root: Path = DEFAULT_CACHE_ROOT,
) -> dict[str, Any]:
    """Build an ensemble on a split from its members' saved predictions.

    The caller enforces the test lock (§4.6): members can only have test predictions once
    their experiment is unlocked.

    Args:
        spec: The ensemble.
        split: ``val`` or ``test``.
        runs_root: Root folder of the runs.
        ensembles_root: Root folder of the ensembles.
        cache_root: Root of the caches (the members' cache is ``<cache_root>/<fingerprint>``).

    Returns:
        The metrics written to ``eval/<split>/metrics.json``.

    Raises:
        FileNotFoundError: If a member run or its predictions for the split are missing.
        ValueError: If a member is not completed, the members were trained on different
            data, a member lacks some windows, or the ensemble folder holds other members.
    """
    weighted = spec.weighted_runs()
    run_dirs = [run_dir_for(spec.experiment, m, s, runs_root) for m, s, _ in weighted]
    metas = [_read_meta(run_dir) for run_dir in run_dirs]
    for run_dir, meta in zip(run_dirs, metas, strict=True):
        if meta.get("status") != "completed":
            raise ValueError(f"{run_dir}: member run is not completed")
    fingerprints = {meta.get("data_fingerprint") for meta in metas}
    if len(fingerprints) != 1 or None in fingerprints:
        raise ValueError(f"ensemble '{spec.name}': members use different data {fingerprints}")

    windows = load_window_set(Path(cache_root) / fingerprints.pop(), split)
    ids = windows.meta["window_id"].to_numpy()
    predictions = np.stack(
        [_aligned_predictions(run_dir, split, ids, spec) for run_dir in run_dirs]
    )
    weights = np.array([w for _, _, w in weighted])
    ensemble = combine(predictions, weights)

    metrics = compute_metrics(ensemble, windows, split, ENSEMBLE_CHECKPOINT)
    decomposition = ambiguity_decomposition(predictions, weights, windows.P_true)
    decomposition["members"] = [
        {"run": _label(spec.experiment, m, s), "weight": w, "ade_km": float(ade)}
        for (m, s, w), ade in zip(
            weighted,
            np.linalg.norm(predictions - windows.P_true, axis=-1).mean(axis=(1, 2)),
            strict=True,
        )
    ]
    metrics["ambiguity"] = decomposition

    out_dir = Path(ensembles_root) / spec.name
    _write_meta(out_dir, spec, runs_root, metas, split)
    buffer = io.BytesIO()
    positions_table(ids, ensemble).to_parquet(buffer, index=False)
    atomic_write_bytes(out_dir / "predictions" / f"{split}.parquet", buffer.getvalue())
    atomic_write_json(out_dir / "eval" / split / "metrics.json", metrics)
    return metrics


def _label(experiment: str, model: str, seed: int) -> str:
    """Return the short name of a member run, e.g. ``main/mlp/seed_1``."""
    return f"{experiment}/{model}/seed_{seed}"


def _read_meta(run_dir: Path) -> dict[str, Any]:
    """Read a member run's ``meta.json``.

    Args:
        run_dir: Run folder.

    Returns:
        The metadata.

    Raises:
        FileNotFoundError: If the run does not exist.
    """
    path = Path(run_dir) / "meta.json"
    if not path.is_file():
        raise FileNotFoundError(f"member run not found: {run_dir}")
    return json.loads(path.read_text(encoding="utf-8"))


def _aligned_predictions(
    run_dir: Path, split: str, ids: np.ndarray, spec: EnsembleSpec
) -> np.ndarray:
    """Read a member's predicted positions in the order of the split's windows.

    Args:
        run_dir: Member run folder.
        split: Split of the predictions.
        ids: Window ids of the split, in cache order.
        spec: The ensemble (for the error message).

    Returns:
        Positions ``(N, T, 3)``, float64.

    Raises:
        FileNotFoundError: If the member has no predictions for the split.
        ValueError: If some windows of the split have no prediction.
    """
    path = Path(run_dir) / "predictions" / f"{split}.parquet"
    if not path.is_file():
        model = Path(run_dir).parent.name
        raise FileNotFoundError(
            f"{path} is missing: run `trajair evaluate --experiment {spec.experiment} "
            f"--models {model} --split {split}` first"
        )
    predicted_ids, positions = positions_from_table(pd.read_parquet(path))
    index = pd.Index(predicted_ids).get_indexer(ids)
    if (index < 0).any():
        raise ValueError(f"{path}: {int((index < 0).sum())} windows of {split} have no prediction")
    return positions[index].astype(np.float64)


def _member_records(spec: EnsembleSpec, runs_root: Path) -> list[dict[str, Any]]:
    """Describe the members as stored in ``meta.json`` (used to detect a changed composition).

    Args:
        spec: The ensemble.
        runs_root: Root folder of the runs.

    Returns:
        One ``{run, weight, config_hash}`` record per member run.
    """
    return [
        {
            "run": _label(spec.experiment, model, seed),
            "weight": weight,
            "config_hash": _read_meta(run_dir_for(spec.experiment, model, seed, runs_root)).get(
                "config_hash"
            ),
        }
        for model, seed, weight in spec.weighted_runs()
    ]


def _write_meta(
    out_dir: Path,
    spec: EnsembleSpec,
    runs_root: Path,
    metas: list[dict[str, Any]],
    split: str,
) -> None:
    """Create the ensemble's ``meta.json``, or check that the stored one has the same members.

    An existing ``meta.json`` is left unchanged (so rebuilding does not touch tracked
    files), except that a test build stamps ``test_evaluated_at`` once.

    Args:
        out_dir: Ensemble folder.
        spec: The ensemble.
        runs_root: Root folder of the runs.
        metas: The member runs' metadata, in member order.
        split: Split being built.

    Raises:
        ValueError: If the folder already holds an ensemble with other members.
    """
    path = out_dir / "meta.json"
    members = _member_records(spec, runs_root)
    if path.is_file():
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta["members"] != members:
            raise ValueError(
                f"{out_dir} holds ensemble '{spec.name}' with other members; "
                "a new composition needs a new name"
            )
    else:
        n_params = [m.get("n_params") for m in metas]
        meta = {
            "name": spec.name,
            "experiment": spec.experiment,
            "weighting": WEIGHTING,
            "members": members,
            "n_members": len(members),
            "data_fingerprint": metas[0].get("data_fingerprint"),
            "n_params": None if None in n_params else int(sum(n_params)),
            "train_time_s": round(sum(float(m.get("train_time_s") or 0.0) for m in metas), 3),
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "test_evaluated_at": None,
            **git_info(),
        }
    if split == "test" and meta.get("test_evaluated_at") is None:
        meta["test_evaluated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    elif path.is_file():
        return
    atomic_write_json(path, meta)

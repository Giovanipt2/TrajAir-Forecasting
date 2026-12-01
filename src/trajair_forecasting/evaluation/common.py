"""Metrics of saved predictions on a chosen set of windows (ablations, PROJECT_PLAN §4.1).

Experiments with a longer history (``abl_hist30``, ``abl_hist60``) have fewer windows: a
window needs ``obs_len`` seconds of past inside its segment. To compare them fairly with the
11 s models, every variant is scored on the **same windows**, matched by ``window_id``
(the same id means the same aircraft, the same last observed second and so the same
target, whatever the history length).

The metrics are recomputed from a run's saved predictions (``predictions/<split>.parquet``)
and the true positions of the run's own cache; nothing is retrained or rewritten.
"""

import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from trajair_forecasting.data.cache import DEFAULT_CACHE_ROOT, load_window_set
from trajair_forecasting.evaluation.metrics import overall_metrics, positions_from_table


def window_ids(cache_dir: Path, split: str = "val") -> np.ndarray:
    """Return the window ids of one split of a cache.

    Args:
        cache_dir: Cache folder.
        split: ``train``, ``val`` or ``test``.

    Returns:
        The ``window_id`` strings, in the cache's order (read from the split's metadata
        file only, without loading the arrays).
    """
    return pd.read_parquet(Path(cache_dir) / f"meta_{split}.parquet", columns=["window_id"])[
        "window_id"
    ].to_numpy()


def common_window_ids(cache_dirs: Iterable[Path], split: str = "val") -> np.ndarray:
    """Return the window ids present in every given cache.

    Args:
        cache_dirs: Cache folders (one per data configuration being compared).
        split: Split whose windows are intersected.

    Returns:
        The sorted ids common to all caches.

    Raises:
        ValueError: If no cache is given.
    """
    common: set[str] | None = None
    for cache_dir in cache_dirs:
        ids = set(window_ids(cache_dir, split).tolist())
        common = ids if common is None else common & ids
    if common is None:
        raise ValueError("at least one cache is needed")
    return np.array(sorted(common))


def metrics_on_windows(
    run_dir: Path,
    ids: np.ndarray,
    split: str = "val",
    cache_root: Path = DEFAULT_CACHE_ROOT,
) -> dict[str, float]:
    """Recompute a run's overall metrics on a subset of its windows.

    Args:
        run_dir: Completed run folder (``meta.json`` with ``data_fingerprint`` and
            ``predictions/<split>.parquet``).
        ids: Window ids to keep; ids the run has no prediction for are counted as missing.
        split: Split of the saved predictions.
        cache_root: Root of the caches (the run's cache is ``<cache_root>/<fingerprint>``).

    Returns:
        :func:`~trajair_forecasting.evaluation.metrics.overall_metrics` on the kept windows,
        plus ``n_windows`` (kept) and ``n_missing`` (requested ids without prediction).

    Raises:
        FileNotFoundError: If the predictions or the cache are missing.
        ValueError: If none of the requested windows has a prediction.
    """
    meta = json.loads((Path(run_dir) / "meta.json").read_text(encoding="utf-8"))
    windows = load_window_set(Path(cache_root) / meta["data_fingerprint"], split)
    table = pd.read_parquet(Path(run_dir) / "predictions" / f"{split}.parquet")
    predicted_ids, predicted = positions_from_table(table)

    wanted = pd.Index(np.asarray(ids))
    in_predictions = pd.Index(predicted_ids).get_indexer(wanted)
    in_cache = pd.Index(windows.meta["window_id"].to_numpy()).get_indexer(wanted)
    kept = (in_predictions >= 0) & (in_cache >= 0)
    if not kept.any():
        raise ValueError(f"{run_dir}: none of the {len(wanted)} requested windows was predicted")

    metrics = overall_metrics(
        predicted[in_predictions[kept]].astype(np.float64),
        windows.P_true[in_cache[kept]].astype(np.float64),
    )
    return {**metrics, "n_windows": int(kept.sum()), "n_missing": int((~kept).sum())}

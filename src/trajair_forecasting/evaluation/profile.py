"""Inference cost of a run: latency and FLOPs (EXECUTION_PLAN step 3.2, §4.4).

**Latency** is the wall time of one call to the model's ``predict``: raw windows (NumPy)
in, offsets (NumPy) out. It is what a user of the model pays, and it is the same call for
every model of the ladder. For networks it includes the standardisation, the copy to the
device and the copy back.

- Batch sizes: 1 window (one aircraft, the real-time case) and 1,024 windows; the latter is
  also reported per window.
- Devices: the CPU for every model; also the accelerator (MPS on the reference M5, CUDA
  elsewhere) for networks. Classical and physics models run on the CPU only.
- Protocol: 20 warm-up calls, then the **median** of 200 calls (batch 1) or 50 calls
  (batch 1,024); the median ignores rare pauses of the operating system.
- Inputs: the first windows of the run's validation cache; the cost does not depend on
  the values.

**FLOPs per sample** come from :meth:`~trajair_forecasting.models.base.Forecaster.
flops_per_sample`: PyTorch's counter for networks (already stored at training time),
analytical for Ridge and constant velocity, and ``None`` for k-NN and LightGBM, which are
compared by latency.

The result is the ``profile`` block of the run's ``meta.json`` (the only change to the run
folder, besides filling ``flops_per_sample`` / ``flops_method`` when they are still empty).
Run on the reference machine only, so that every latency is comparable.
"""

import statistics
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from trajair_forecasting.data.cache import load_window_set
from trajair_forecasting.data.download import DEFAULT_DATA_ROOT
from trajair_forecasting.evaluation.evaluate import restore_model
from trajair_forecasting.models.base import Forecaster
from trajair_forecasting.registry.run import RunRecord
from trajair_forecasting.utils.env import machine_info

WARMUP_CALLS = 20
"""Calls made before timing, to fill caches and compile kernels."""

TIMED_CALLS: dict[int, int] = {1: 200, 1024: 50}
"""Timed calls per batch size; the latency is their median."""


def median_latency_ms(
    predict: Callable[[np.ndarray], Any], X: np.ndarray, calls: int, warmup: int = WARMUP_CALLS
) -> float:
    """Measure the median wall time of ``predict(X)``.

    Args:
        predict: The prediction function (its result is discarded).
        X: Input windows.
        calls: Number of timed calls.
        warmup: Number of untimed calls made first.

    Returns:
        The median time of one call, in milliseconds.

    Raises:
        ValueError: If ``calls`` is not positive.
    """
    if calls < 1:
        raise ValueError("at least one timed call is needed")
    for _ in range(warmup):
        predict(X)
    times = []
    for _ in range(calls):
        start = time.perf_counter()
        predict(X)
        times.append(time.perf_counter() - start)
    return 1000 * statistics.median(times)


def profile_devices(model: Forecaster, accelerator: torch.device) -> list[torch.device]:
    """Return the devices a model is profiled on.

    Args:
        model: The model.
        accelerator: The machine's accelerator (``get_device``); ignored when it is the CPU.

    Returns:
        The CPU, plus the accelerator for networks.
    """
    devices = [torch.device("cpu")]
    if model.family == "deep" and accelerator.type != "cpu":
        devices.append(accelerator)
    return devices


def measure_latencies(
    model: Forecaster,
    X: np.ndarray,
    devices: list[torch.device],
    timed_calls: dict[int, int] = TIMED_CALLS,
    warmup: int = WARMUP_CALLS,
) -> dict[str, dict[str, float]]:
    """Measure the latency of ``model.predict`` per device and batch size.

    Args:
        model: The fitted model. Networks are moved to each device in turn (their
            ``device`` attribute); the others always run on the CPU.
        X: Input windows; the first ``max(timed_calls)`` are used.
        devices: Devices to measure on.
        timed_calls: Timed calls per batch size.
        warmup: Untimed calls per measurement.

    Returns:
        ``{device: {"batch_<b>_ms": ..., "per_sample_<b>_ms": ...}}`` for each batch size
        ``b`` (the per-sample value only for ``b > 1``).

    Raises:
        ValueError: If ``X`` has fewer windows than the largest batch.
    """
    largest = max(timed_calls)
    if len(X) < largest:
        raise ValueError(f"profiling needs {largest} windows, got {len(X)}")
    latencies: dict[str, dict[str, float]] = {}
    for device in devices:
        if model.family == "deep":
            model.device = device
        row: dict[str, float] = {}
        for batch, calls in sorted(timed_calls.items()):
            ms = median_latency_ms(model.predict, X[:batch], calls, warmup)
            row[f"batch_{batch}_ms"] = round(ms, 4)
            if batch > 1:
                row[f"per_sample_{batch}_ms"] = round(ms / batch, 6)
        latencies[device.type] = row
    return latencies


def profile_run(
    record: RunRecord,
    accelerator: torch.device,
    data_root: Path = DEFAULT_DATA_ROOT,
    cache_root: Path | None = None,
    timed_calls: dict[int, int] | None = None,
    warmup: int | None = None,
) -> dict[str, Any]:
    """Profile a completed run and write the result to its ``meta.json``.

    Writes the ``profile`` block, and fills ``flops_per_sample`` / ``flops_method`` if they
    are still empty (physics and classical runs; networks have them from training).

    Args:
        record: The completed run.
        accelerator: The machine's accelerator, used for networks besides the CPU.
        data_root: Folder that contains the week folders.
        cache_root: Root of the caches (default: ``<data_root>/cache``).
        timed_calls: Timed calls per batch size (default: :data:`TIMED_CALLS`).
        warmup: Untimed calls per measurement (default: :data:`WARMUP_CALLS`).

    Returns:
        The ``profile`` block.

    Raises:
        ValueError: If the run cannot be restored (see
            :func:`~trajair_forecasting.evaluation.evaluate.restore_model`).
    """
    timed_calls = TIMED_CALLS if timed_calls is None else timed_calls
    warmup = WARMUP_CALLS if warmup is None else warmup
    model, cache_dir = restore_model(record, data_root, cache_root)
    X = load_window_set(cache_dir, "val").X[: max(timed_calls)]
    devices = profile_devices(model, accelerator)
    block = {
        "reference_machine": machine_info()["machine"],
        "profiled_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "torch": torch.__version__,
        "cpu_threads": torch.get_num_threads(),
        "model_threads": getattr(model, "n_jobs", None),
        "warmup_calls": warmup,
        "timed_calls": {str(b): n for b, n in sorted(timed_calls.items())},
        "statistic": "median",
        "latency_ms": measure_latencies(model, X, devices, timed_calls, warmup),
    }
    updates: dict[str, Any] = {"profile": block}
    if record.meta.get("flops_per_sample") is None and record.meta.get("flops_method") is None:
        flops, method = model.flops_per_sample()
        updates.update(flops_per_sample=flops, flops_method=method)
    record.update_meta(**updates)
    return block

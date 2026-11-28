"""Environment information recorded in each run's ``meta.json`` (EXECUTION_PLAN §4.4).

:func:`git_info` gives the code version (``git_commit``, ``git_dirty``) and
:func:`machine_info` the hardware and library versions (``machine``, ``device``,
``python``, ``torch``, ``numpy``). The machine is described by its processor and system,
never by its host name, because ``meta.json`` is committed and host names often contain a
person's name.
"""

import platform
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch

_SUBPROCESS_TIMEOUT_S = 10


def _git(args: list[str], repo_dir: Path | None) -> str | None:
    """Run a git command and return its standard output.

    Args:
        args: Arguments after ``git``.
        repo_dir: Folder to run in; ``None`` means the working directory.

    Returns:
        The stripped output, or ``None`` if git is missing, the folder is not a
        repository, or the command fails.
    """
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=_SUBPROCESS_TIMEOUT_S,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def git_info(repo_dir: Path | None = None) -> dict[str, Any]:
    """Return the current commit and whether tracked files have uncommitted changes.

    Untracked files are ignored: new run folders appear while training and must not mark
    the code as modified.

    Args:
        repo_dir: Folder inside the repository; ``None`` means the working directory.

    Returns:
        ``{"git_commit": <full hash or None>, "git_dirty": <bool or None>}``; both values
        are ``None`` outside a git repository or when git is not installed.
    """
    commit = _git(["rev-parse", "HEAD"], repo_dir)
    if commit is None:
        return {"git_commit": None, "git_dirty": None}
    status = _git(["status", "--porcelain", "--untracked-files=no"], repo_dir)
    return {"git_commit": commit, "git_dirty": None if status is None else bool(status)}


def _processor_name() -> str:
    """Return a human-readable processor name.

    Returns:
        For example ``"Apple M5 Pro"`` on macOS (``sysctl``) or the ``model name`` of
        ``/proc/cpuinfo`` on Linux; falls back to the architecture name.
    """
    if platform.system() == "Darwin":
        try:
            name = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=_SUBPROCESS_TIMEOUT_S,
                check=True,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            name = ""
        if name:
            return name
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(errors="replace").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def machine_info(device: torch.device | str | None = None) -> dict[str, Any]:
    """Describe the machine, the device and the library versions of a run.

    Args:
        device: Device the run uses; a CUDA device also records the GPU name. ``None``
            leaves the ``device`` field empty.

    Returns:
        ``{"machine", "device", "python", "torch", "numpy"}``, for example
        ``{"machine": "Apple M5 Pro (arm64, macOS-27.2.1)", "device": "mps", ...}``.
    """
    device_name = None
    if device is not None:
        device = torch.device(device)
        device_name = str(device)
        if device.type == "cuda" and torch.cuda.is_available():
            device_name = f"{device} ({torch.cuda.get_device_name(device)})"
    system = platform.platform(terse=True)
    return {
        "machine": f"{_processor_name()} ({platform.machine()}, {system})",
        "device": device_name,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }

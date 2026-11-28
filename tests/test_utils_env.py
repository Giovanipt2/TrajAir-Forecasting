"""Tests of the git and machine information recorded in ``meta.json`` (EXECUTION_PLAN step 0.4)."""

import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from trajair_forecasting.utils.env import git_info, machine_info

requires_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
"""Marker that skips a test on machines without git."""


def git(repo: Path, *args: str) -> None:
    """Run a git command in a test repository with a throw-away identity.

    Args:
        repo: Repository folder.
        *args: Arguments after ``git``.
    """
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


@requires_git
def test_git_info_outside_a_repository(tmp_path: Path) -> None:
    """Outside a repository both values are None."""
    assert git_info(tmp_path) == {"git_commit": None, "git_dirty": None}


@requires_git
def test_git_info_reports_commit_and_dirty_flag(tmp_path: Path) -> None:
    """The commit hash is reported; only changes to tracked files mark the tree dirty."""
    git(tmp_path, "init", "-q")
    (tmp_path / "code.py").write_text("x = 1\n")
    git(tmp_path, "add", "code.py")
    git(tmp_path, "commit", "-q", "-m", "first")

    clean = git_info(tmp_path)
    (tmp_path / "new_run.json").write_text("{}")
    untracked_only = git_info(tmp_path)
    (tmp_path / "code.py").write_text("x = 2\n")
    modified = git_info(tmp_path)

    assert len(clean["git_commit"]) == 40
    assert clean["git_dirty"] is False
    assert untracked_only["git_dirty"] is False
    assert modified["git_dirty"] is True
    assert modified["git_commit"] == clean["git_commit"]


def test_machine_info_fields_and_versions() -> None:
    """The fields expected by meta.json are present, with the running versions."""
    info = machine_info(torch.device("cpu"))

    assert set(info) == {"machine", "device", "python", "torch", "numpy"}
    assert info["device"] == "cpu"
    assert info["python"] == platform.python_version()
    assert info["torch"] == torch.__version__
    assert info["numpy"] == np.__version__
    assert platform.machine() in info["machine"]


def test_machine_info_without_device() -> None:
    """Without a device the device field is left empty."""
    assert machine_info()["device"] is None


def test_machine_info_does_not_contain_the_host_name() -> None:
    """The host name (often a person's name) never enters meta.json."""
    host = platform.node().split(".")[0]
    if not host:
        pytest.skip("no host name on this machine")

    assert host not in machine_info()["machine"]

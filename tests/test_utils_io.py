"""Tests of the atomic writes and CSV helpers (EXECUTION_PLAN step 0.4)."""

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from trajair_forecasting.utils import io as io_module
from trajair_forecasting.utils.io import (
    append_csv_row,
    atomic_torch_save,
    atomic_write_json,
    atomic_write_text,
    truncate_csv,
)


def temporary_files(folder: Path) -> list[str]:
    """List the temporary files left in a folder by an atomic write.

    Args:
        folder: Folder to inspect.

    Returns:
        Names of the ``.*.tmp`` files in the folder.
    """
    return sorted(path.name for path in folder.iterdir() if path.name.endswith(".tmp"))


def test_atomic_write_text_creates_parents_and_replaces(tmp_path: Path) -> None:
    """The text is written (parents created), replaced on rewrite, with no temporary left."""
    target = tmp_path / "run" / "train.log"

    atomic_write_text(target, "first\n")
    atomic_write_text(target, "second\n")

    assert target.read_text() == "second\n"
    assert temporary_files(target.parent) == []


def test_text_write_interrupted_before_rename_keeps_previous_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure after the data is written but before the rename leaves the old file."""
    target = tmp_path / "meta.json"
    target.write_text("previous")

    def failing_fsync(fd: int) -> None:
        """Simulate a crash while the new content is being flushed."""
        raise OSError("simulated crash")

    monkeypatch.setattr(io_module.os, "fsync", failing_fsync)

    with pytest.raises(OSError, match="simulated crash"):
        atomic_write_text(target, "new content")

    assert target.read_text() == "previous"
    assert temporary_files(tmp_path) == []


def test_torch_save_interrupted_mid_write_keeps_previous_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A save that dies after writing part of the file leaves the previous checkpoint intact."""
    target = tmp_path / "last.pt"
    atomic_torch_save({"epoch": 1}, target)

    def partial_save(obj: Any, handle: Any) -> None:
        """Write some bytes, then fail as if the process were interrupted."""
        handle.write(b"partial checkpoint bytes")
        raise KeyboardInterrupt

    monkeypatch.setattr(io_module.torch, "save", partial_save)

    with pytest.raises(KeyboardInterrupt):
        atomic_torch_save({"epoch": 2}, target)

    monkeypatch.undo()
    assert torch.load(target)["epoch"] == 1
    assert temporary_files(tmp_path) == []


def test_atomic_torch_save_round_trip(tmp_path: Path) -> None:
    """A saved state dict loads back identical."""
    model = torch.nn.Linear(3, 2)
    target = tmp_path / "checkpoints" / "best.pt"

    atomic_torch_save(model.state_dict(), target)
    restored = torch.load(target)

    assert all(torch.equal(restored[key], value) for key, value in model.state_dict().items())


def test_atomic_write_json_converts_numpy_and_paths(tmp_path: Path) -> None:
    """NumPy scalars and arrays and paths are written as plain JSON values."""
    target = tmp_path / "metrics.json"
    data = {
        "ade": np.float32(0.25),
        "n": np.int64(3),
        "by_horizon": np.array([0.5, 1.0]),
        "path": Path("runs/main"),
    }

    atomic_write_json(target, data)

    assert json.loads(target.read_text()) == {
        "ade": 0.25,
        "n": 3,
        "by_horizon": [0.5, 1.0],
        "path": "runs/main",
    }
    assert target.read_text().endswith("\n")


def test_unserialisable_json_keeps_previous_file(tmp_path: Path) -> None:
    """A value that cannot be serialised raises and leaves the old file untouched."""
    target = tmp_path / "meta.json"
    atomic_write_json(target, {"status": "running"})

    with pytest.raises(TypeError):
        atomic_write_json(target, {"status": object()})

    assert json.loads(target.read_text()) == {"status": "running"}
    assert temporary_files(tmp_path) == []


def test_append_csv_row_writes_header_once(tmp_path: Path) -> None:
    """The header is written with the first row; later rows are appended in order."""
    target = tmp_path / "history.csv"

    append_csv_row(target, {"epoch": 1, "val_ade": 0.5})
    append_csv_row(target, {"epoch": 2, "val_ade": 0.4})

    assert target.read_text() == "epoch,val_ade\n1,0.5\n2,0.4\n"


def test_append_csv_row_accepts_any_key_order(tmp_path: Path) -> None:
    """Columns are matched by name, so the row's key order does not matter."""
    target = tmp_path / "history.csv"

    append_csv_row(target, {"epoch": 1, "val_ade": 0.5})
    append_csv_row(target, {"val_ade": 0.4, "epoch": 2})

    assert target.read_text() == "epoch,val_ade\n1,0.5\n2,0.4\n"


def test_append_csv_row_rejects_different_columns(tmp_path: Path) -> None:
    """A row with other columns than the file raises instead of corrupting it."""
    target = tmp_path / "history.csv"
    append_csv_row(target, {"epoch": 1, "val_ade": 0.5})

    with pytest.raises(ValueError, match="differ"):
        append_csv_row(target, {"epoch": 2, "val_fde": 0.9})

    assert target.read_text() == "epoch,val_ade\n1,0.5\n"


def test_truncate_csv_keeps_rows_up_to_max_epoch(tmp_path: Path) -> None:
    """Rows after the last checkpointed epoch are dropped; the header stays."""
    target = tmp_path / "history.csv"
    for epoch in range(1, 6):
        append_csv_row(target, {"epoch": epoch, "val_ade": 1.0 / epoch})

    removed = truncate_csv(target, max_epoch=3)

    assert removed == 2
    assert [line.split(",")[0] for line in target.read_text().splitlines()] == [
        "epoch",
        "1",
        "2",
        "3",
    ]
    assert truncate_csv(target, max_epoch=3) == 0


def test_truncate_csv_on_missing_file_does_nothing(tmp_path: Path) -> None:
    """Truncating a history that does not exist yet is a no-op."""
    assert truncate_csv(tmp_path / "history.csv", max_epoch=3) == 0
    assert not (tmp_path / "history.csv").exists()


def test_truncate_csv_requires_the_epoch_column(tmp_path: Path) -> None:
    """A file without the epoch column raises."""
    target = tmp_path / "history.csv"
    append_csv_row(target, {"step": 1})

    with pytest.raises(ValueError, match="epoch"):
        truncate_csv(target, max_epoch=1)


def test_written_files_get_normal_permissions(tmp_path: Path) -> None:
    """Atomic writes respect the umask like a plain write (no private 0600 files)."""
    atomic_write_text(tmp_path / "atomic.txt", "x")
    (tmp_path / "plain.txt").write_text("x")

    assert os.stat(tmp_path / "atomic.txt").st_mode == os.stat(tmp_path / "plain.txt").st_mode

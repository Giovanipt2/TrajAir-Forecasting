"""Atomic file writes and small CSV helpers (EXECUTION_PLAN §4.5, step 0.4).

Every checkpoint, JSON or CSV file is first written to a temporary file in the same
folder, flushed to disk, and then renamed over the target with :func:`os.replace`, which
is atomic. A crash therefore leaves either the previous version or the new one, never a
partial file. Temporary files are named ``.<name>.<random>.tmp`` and are removed if the
write fails; only a hard kill (for example ``SIGKILL``) can leave one behind.
"""

import csv
import io
import json
import os
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import torch


def _atomic_write(path: Path, write: Callable[[BinaryIO], None]) -> None:
    """Write a file atomically through a callback.

    Args:
        path: Target file; its parent folders are created if needed.
        write: Function that writes the whole content to the binary file it receives.

    Raises:
        Exception: Whatever ``write`` raises; the target is then left untouched and the
            temporary file is removed.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("xb") as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write a binary file atomically (for example a PNG figure or a Parquet table).

    Args:
        path: Target file.
        data: Full content of the file.
    """
    _atomic_write(path, lambda handle: handle.write(data))


def atomic_write_text(path: Path, text: str) -> None:
    """Write a UTF-8 text file atomically.

    Args:
        path: Target file.
        text: Full content of the file.
    """
    atomic_write_bytes(path, text.encode("utf-8"))


def _json_default(value: Any) -> Any:
    """Convert values the ``json`` module cannot serialise by itself.

    Args:
        value: Value found while serialising.

    Returns:
        A plain Python equivalent: NumPy scalars and arrays become numbers and lists,
        paths become strings.

    Raises:
        TypeError: If the value has no known conversion.
    """
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"object of type {type(value).__name__} is not JSON serialisable")


def atomic_write_json(path: Path, data: Any) -> None:
    """Write a JSON file atomically (indented, UTF-8, trailing newline).

    NumPy scalars and arrays and :class:`~pathlib.Path` objects are converted to plain
    values, so metrics computed with NumPy can be written directly.

    Args:
        path: Target file.
        data: JSON-serialisable value.

    Raises:
        TypeError: If ``data`` contains a value that cannot be serialised; the target is
            then left untouched.
    """
    text = json.dumps(data, indent=2, ensure_ascii=False, default=_json_default) + "\n"
    atomic_write_text(path, text)


def atomic_torch_save(obj: Any, path: Path) -> None:
    """Save an object with :func:`torch.save` atomically.

    Args:
        obj: Object to save (for example a checkpoint dictionary).
        path: Target file.
    """
    _atomic_write(path, lambda handle: torch.save(obj, handle))


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a CSV file with a header row.

    Args:
        path: File to read.

    Returns:
        The column names and the rows (values as strings); both empty if the file is
        missing or empty.
    """
    if not path.exists():
        return [], []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def _write_csv(path: Path, columns: list[str], rows: list[Mapping[str, Any]]) -> None:
    """Write a CSV file with a header row, atomically.

    Args:
        path: Target file.
        columns: Column names, in order.
        rows: Rows to write, as mappings from column name to value.
    """
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(path, buffer.getvalue())


def append_csv_row(path: Path, row: Mapping[str, Any]) -> None:
    """Append one row to a CSV file, writing the header if the file is new.

    The file is rewritten atomically (history files hold at most a few hundred rows), so
    an interrupted append never leaves a half-written line.

    Args:
        path: CSV file (created if missing).
        row: Values of the new row; its keys, in order, define the columns of a new file.

    Raises:
        ValueError: If the row's columns differ from those of the existing file.
    """
    path = Path(path)
    columns, rows = _read_csv(path)
    if not columns:
        columns = list(row)
    elif set(row) != set(columns):
        raise ValueError(f"{path}: row columns {list(row)} differ from the file's {columns}")
    _write_csv(path, columns, [*rows, row])


def truncate_csv(path: Path, max_epoch: int, column: str = "epoch") -> int:
    """Drop every row whose epoch is greater than ``max_epoch``, atomically.

    Used on resume so that ``history.csv`` ends at the last checkpointed epoch and no
    row is duplicated (§4.5).

    Args:
        path: CSV file; nothing happens if it does not exist.
        max_epoch: Last epoch to keep.
        column: Name of the integer epoch column.

    Returns:
        The number of rows removed.

    Raises:
        ValueError: If the file has no ``column`` column.
    """
    path = Path(path)
    columns, rows = _read_csv(path)
    if not columns:
        return 0
    if column not in columns:
        raise ValueError(f"{path}: no '{column}' column in {columns}")
    kept = [row for row in rows if int(row[column]) <= max_epoch]
    if len(kept) != len(rows):
        _write_csv(path, columns, kept)
    return len(rows) - len(kept)

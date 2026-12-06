"""Build the course submission archive, under the 50 MB limit.

Usage (from the repository root)::

    uv run python scripts/make_submission.py

The archive ``dist/[2IA-3A-DL] <names>.zip`` holds one folder, ``TrajAir-Forecasting/``, with
the files tracked by git, by order of relevance:

1. essential: code, configurations, tests, notebook, README, EDA findings, generated
   results, report (sources and PDF) and slides;
2. the small files of every run (configurations, metadata, histories, metrics, logs, Optuna
   studies), which regenerate every table of the report;
3. the checkpoints of the main networks (MLP, GRU, Transformer, three seeds each), so that
   evaluation, ensembles and the demo run without retraining.

Left out, because they do not fit: the ablation checkpoints and the per-epoch prediction
figures of the runs. The data are not included either: ``uv run trajair download-data``
fetches them (see the README). A ``SUBMISSION.txt`` file inside the archive lists all this.
The script stops without writing anything if the archive would exceed the limit.
"""

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

LIMIT_BYTES = 50_000_000
"""Size limit of the submission (50 MB)."""

ARCHIVE_NAME = "[2IA-3A-DL] Anne Faury - Giovani Mambrim Leme - Richard Chalmers - Sami Nfifi.zip"
"""Required name: ``[2IA-3A-DL] NAME_1 - NAME_2 - ... .zip`` (full names, alphabetical)."""

ROOT_FOLDER = "TrajAir-Forecasting"
"""Folder that holds everything inside the archive."""

MAIN_CHECKPOINTS = ("runs/main/mlp/", "runs/main/gru/", "runs/main/transformer/")
"""Run folders whose checkpoints are kept (tier 3)."""

EDITOR_FOLDERS = (".vscode/",)
"""Personal editor settings, never part of the submission."""

NOTE = """TrajAir Forecasting: submission archive
=========================================

Contents
- Source code (src/, demo/, scripts/), configurations (configs/), tests (tests/),
  exploratory notebook (notebooks/), README.md and docs/EDA_FINDINGS.md.
- Results: results/*.csv; report: report/TrajAir_Forecasting_Report.pdf with its LaTeX
  sources, generated tables and figures; slides: slides/TrajAir_Forecasting_Slides.pdf.
- Every run of runs/: configuration, metadata, history, metrics, logs and Optuna studies.
- Checkpoints of the main networks (runs/main/{{mlp,gru,transformer}}/seed_*/checkpoints/).

Not included (50 MB limit)
- The data: `uv run trajair download-data` fetches the four TrajAir weeks from KiltHub
  (DOI 10.1184/R1/14866251), then `uv run trajair prepare-data` builds the window cache.
- The checkpoints of the ablation runs ({n_ablation} files) and the per-epoch prediction
  figures of the runs ({n_png} files). Retraining an ablation:
  `uv run trajair train --experiment <name> --force` (see README §10).
- Saved predictions (always local): `uv run trajair evaluate --experiment main --split test`
  regenerates them, then `uv run trajair ensemble --split test` builds the ensembles.

Quick start: see README.md, sections 9 (installation) and 10 (reproducing the results).
"""


def tracked_files() -> list[str]:
    """Return the files tracked by git (the published state of the repository).

    Returns:
        Paths relative to the repository root.

    Raises:
        subprocess.CalledProcessError: If git fails.
    """
    out = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True)
    return [line for line in out.stdout.splitlines() if Path(line).is_file()]


def select(files: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Split the tracked files into kept files and the two excluded groups.

    Args:
        files: Tracked files.

    Returns:
        ``(kept, ablation_checkpoints, run_figures)``; editor settings are dropped.
    """
    kept, ablation_ckpt, run_png = [], [], []
    for name in files:
        if name.startswith(EDITOR_FOLDERS):
            continue
        if name.startswith("runs/") and name.endswith(".pt"):
            (kept if name.startswith(MAIN_CHECKPOINTS) else ablation_ckpt).append(name)
        elif name.startswith("runs/") and name.endswith(".png"):
            run_png.append(name)
        else:
            kept.append(name)
    return kept, ablation_ckpt, run_png


def build(output: Path) -> int:
    """Write the archive, or stop if it would exceed the limit.

    Args:
        output: Destination ``.zip`` path.

    Returns:
        The archive size in bytes.

    Raises:
        SystemExit: If the archive is over :data:`LIMIT_BYTES` (the partial file is removed).
    """
    kept, ablation_ckpt, run_png = select(tracked_files())
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(kept):
            archive.write(name, f"{ROOT_FOLDER}/{name}")
        note = NOTE.format(n_ablation=len(ablation_ckpt), n_png=len(run_png))
        archive.writestr(f"{ROOT_FOLDER}/SUBMISSION.txt", note)
    size = tmp.stat().st_size
    if size > LIMIT_BYTES:
        tmp.unlink()
        raise SystemExit(f"archive would be {size / 1e6:.1f} MB, over the 50 MB limit")
    tmp.replace(output)
    print(f"wrote {output} ({size / 1e6:.1f} MB, {len(kept) + 1} files)")
    return size


def main() -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=Path("dist"))
    args = parser.parse_args()
    if not Path("pyproject.toml").is_file():
        print("run from the repository root", file=sys.stderr)
        return 1
    build(args.output_dir / ARCHIVE_NAME)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

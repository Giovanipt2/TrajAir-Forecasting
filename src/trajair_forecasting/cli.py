"""Command-line entry point of the ``trajair`` tool.

Only the ``download-data`` subcommand exists so far (EXECUTION_PLAN step 0.2).
Step 0.8 adds the remaining subcommands (``prepare-data``, ``tune``, ``train``,
``evaluate``, ``profile``, ``aggregate``, ``figures``) and the common options
(``--device``, ``--force``, ``--dry-run``).
"""

import argparse
import sys
from collections.abc import Sequence

from trajair_forecasting.data.download import DataIntegrityError, download_data


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of the ``trajair`` command.

    Returns:
        A parser with one sub-parser per subcommand; each sub-parser stores its
        handler function in the ``handler`` attribute of the parsed namespace.
    """
    parser = argparse.ArgumentParser(
        prog="trajair",
        description="TrajAir trajectory forecasting: data, training, evaluation and figures.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="command")

    download = subparsers.add_parser(
        "download-data",
        help="download the four TrajAir weeks into data/ and check them",
        description=(
            "Download, unzip and check the four TrajAir weeks in ./data. Weeks that "
            "already pass the scene-count check are not downloaded again."
        ),
    )
    download.set_defaults(handler=_run_download_data)
    return parser


def _run_download_data(args: argparse.Namespace) -> int:
    """Run the ``download-data`` subcommand.

    Args:
        args: Parsed command-line arguments (unused for now).

    Returns:
        0 when every week passes the check, 1 when a download or check fails.
    """
    try:
        download_data()
    except (DataIntegrityError, OSError) as error:
        print(f"trajair download-data: {error}", file=sys.stderr)
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``trajair`` command-line interface.

    Args:
        argv: Arguments without the program name; defaults to ``sys.argv[1:]``.

    Returns:
        The process exit code of the selected subcommand.
    """
    args = build_parser().parse_args(argv)
    return args.handler(args)

"""Tests of the ``trajair`` command-line interface (subcommands available so far)."""

import pytest

from trajair_forecasting import cli
from trajair_forecasting.data.download import DataIntegrityError


def test_download_data_subcommand_is_registered() -> None:
    """``download-data`` parses and selects its handler."""
    args = cli.build_parser().parse_args(["download-data"])

    assert args.command == "download-data"
    assert callable(args.handler)


def test_missing_subcommand_is_a_usage_error() -> None:
    """Running ``trajair`` without a subcommand exits with argparse's usage error code."""
    with pytest.raises(SystemExit) as excinfo:
        cli.main([])

    assert excinfo.value.code == 2


def test_download_data_returns_zero_on_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """A successful download/check gives exit code 0."""
    monkeypatch.setattr(cli, "download_data", lambda: [])

    assert cli.main(["download-data"]) == 0


def test_download_data_returns_one_on_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A failed check gives exit code 1 and an error message on stderr."""

    def failing_download() -> None:
        """Simulate a week that fails the integrity check."""
        raise DataIntegrityError("7days1: expected 233 train / 111 test, found 0 / 0")

    monkeypatch.setattr(cli, "download_data", failing_download)

    assert cli.main(["download-data"]) == 1
    assert "7days1: expected" in capsys.readouterr().err

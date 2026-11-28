"""Tests of the data download and integrity check (EXECUTION_PLAN step 0.2).

Everything runs offline on tiny fake folders and archives: the network download
is replaced by a function that writes a locally built zip file.
"""

import zipfile
from pathlib import Path

import pytest

from trajair_forecasting.data import download
from trajair_forecasting.data.download import (
    DataIntegrityError,
    Downloader,
    SceneCounts,
    check_week,
    count_scene_files,
    download_data,
    extract_week,
)

FAKE_WEEK = "7days9"
"""Name of the fake week registered by the ``fake_week`` fixture."""

FAKE_COUNTS = SceneCounts(train=3, test=2)
"""Expected scene counts of the fake week."""


def make_week_folder(root: Path, week: str, n_train: int, n_test: int) -> None:
    """Create a fake week folder with empty scene files and a stray ``.DS_Store``.

    Args:
        root: Data root that receives the week folder.
        week: Week name.
        n_train: Number of scene files to create in ``processed_data/train``.
        n_test: Number of scene files to create in ``processed_data/test``.
    """
    for split, count in (("train", n_train), ("test", n_test)):
        split_dir = root / week / "processed_data" / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for index in range(1, count + 1):
            (split_dir / f"{index}.txt").write_text("")
        (split_dir / ".DS_Store").write_text("")


def make_week_zip(
    path: Path, week: str, n_train: int, n_test: int, extra: tuple[str, ...] = ()
) -> None:
    """Write a fake week archive laid out like the real ones (``<week>/processed_data/...``).

    Args:
        path: Destination zip file.
        week: Week name used as the top-level folder.
        n_train: Number of train scene files.
        n_test: Number of test scene files.
        extra: Additional entry names to store (for example unsafe paths).
    """
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{week}/raw_data/01-01-21_adsb/1.csv", "raw")
        for split, count in (("train", n_train), ("test", n_test)):
            for index in range(1, count + 1):
                archive.writestr(f"{week}/processed_data/{split}/{index}.txt", "0 1 0 0 0 0 0")
        for name in extra:
            archive.writestr(name, "should not be extracted")


def zip_downloader(n_train: int, n_test: int, calls: list[str]) -> Downloader:
    """Build a fake downloader that writes a fake archive of the fake week.

    Args:
        n_train: Number of train scene files in the archive.
        n_test: Number of test scene files in the archive.
        calls: List that receives every requested URL.

    Returns:
        A function with the same signature as ``download.download_file``.
    """

    def fake_download(url: str, dest: Path) -> None:
        """Record the URL and write the fake archive to ``dest``."""
        calls.append(url)
        make_week_zip(dest, FAKE_WEEK, n_train, n_test)

    return fake_download


@pytest.fixture
def fake_week(monkeypatch: pytest.MonkeyPatch) -> str:
    """Register a fake week with small expected counts and an unreachable URL.

    Args:
        monkeypatch: Pytest fixture used to patch the module-level tables.

    Returns:
        The fake week name.
    """
    monkeypatch.setitem(download.WEEK_URLS, FAKE_WEEK, "https://example.invalid/7days9.zip")
    monkeypatch.setitem(download.EXPECTED_SCENE_COUNTS, FAKE_WEEK, FAKE_COUNTS)
    return FAKE_WEEK


def test_count_scene_files_ignores_non_scene_files(tmp_path: Path) -> None:
    """Only ``.txt`` files are counted; ``.DS_Store`` and sub-folders are ignored."""
    make_week_folder(tmp_path, FAKE_WEEK, n_train=3, n_test=2)
    (tmp_path / FAKE_WEEK / "processed_data" / "train" / "nested").mkdir()

    assert count_scene_files(tmp_path, FAKE_WEEK) == SceneCounts(train=3, test=2)


def test_check_week_passes_with_expected_counts(tmp_path: Path) -> None:
    """A folder with exactly the expected counts passes and reports OK."""
    make_week_folder(tmp_path, FAKE_WEEK, n_train=3, n_test=2)

    check = check_week(tmp_path, FAKE_WEEK, expected=FAKE_COUNTS)

    assert check.ok
    assert check.describe() == f"{FAKE_WEEK}: OK (3 train / 2 test)"


def test_check_week_fails_on_missing_folder(tmp_path: Path) -> None:
    """A missing week folder counts as zero files and fails."""
    check = check_week(tmp_path, FAKE_WEEK, expected=FAKE_COUNTS)

    assert not check.ok
    assert check.found == SceneCounts(train=0, test=0)


@pytest.mark.parametrize(("n_train", "n_test"), [(2, 2), (3, 3), (4, 2)])
def test_check_week_fails_on_wrong_counts(tmp_path: Path, n_train: int, n_test: int) -> None:
    """Any difference from the expected counts, missing or extra files, fails."""
    make_week_folder(tmp_path, FAKE_WEEK, n_train=n_train, n_test=n_test)

    assert not check_week(tmp_path, FAKE_WEEK, expected=FAKE_COUNTS).ok


def test_expected_counts_cover_every_week() -> None:
    """Every downloadable week has expected counts, and the four plan weeks are listed."""
    assert download.WEEKS == ("7days1", "7days2", "7days3", "7days4")
    assert set(download.EXPECTED_SCENE_COUNTS) == set(download.WEEK_URLS)


def test_extract_week_skips_entries_outside_the_week(tmp_path: Path) -> None:
    """Entries outside ``<week>/`` or with unsafe paths are never written."""
    zip_path = tmp_path / "week.zip"
    data_root = tmp_path / "data"
    make_week_zip(
        zip_path,
        FAKE_WEEK,
        n_train=3,
        n_test=2,
        extra=("../evil.txt", "other/x.txt", f"{FAKE_WEEK}/../escape.txt"),
    )

    extract_week(zip_path, data_root, FAKE_WEEK)

    assert count_scene_files(data_root, FAKE_WEEK) == FAKE_COUNTS
    assert sorted(path.name for path in data_root.iterdir()) == [FAKE_WEEK]
    assert not (tmp_path / "evil.txt").exists()
    assert not (data_root / "escape.txt").exists()


def test_extract_week_rejects_archive_without_week(tmp_path: Path) -> None:
    """An archive that does not contain the requested week raises."""
    zip_path = tmp_path / "week.zip"
    make_week_zip(zip_path, "7days8", n_train=1, n_test=1)

    with pytest.raises(DataIntegrityError, match="no entries"):
        extract_week(zip_path, tmp_path / "data", FAKE_WEEK)


def test_extract_week_rejects_invalid_archive(tmp_path: Path) -> None:
    """A file that is not a zip archive (for example an HTML error page) raises."""
    zip_path = tmp_path / "week.zip"
    zip_path.write_text("<html>not a zip</html>")

    with pytest.raises(DataIntegrityError, match="not a valid zip"):
        extract_week(zip_path, tmp_path / "data", FAKE_WEEK)


def test_download_data_skips_complete_week(
    tmp_path: Path, fake_week: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A week that already passes the check is not downloaded and only reports OK."""
    make_week_folder(tmp_path, fake_week, n_train=3, n_test=2)
    calls: list[str] = []

    checks = download_data(tmp_path, [fake_week], downloader=zip_downloader(3, 2, calls))

    assert calls == []
    assert [check.ok for check in checks] == [True]
    assert capsys.readouterr().out == f"{fake_week}: OK (3 train / 2 test)\n"


def test_download_data_rebuilds_missing_week(tmp_path: Path, fake_week: str) -> None:
    """A missing week is downloaded once, extracted, checked, and no temporary file is left."""
    data_root = tmp_path / "data"
    calls: list[str] = []

    checks = download_data(data_root, [fake_week], downloader=zip_downloader(3, 2, calls))

    assert calls == [download.WEEK_URLS[fake_week]]
    assert checks[0].ok
    assert sorted(path.name for path in data_root.iterdir()) == [fake_week]


def test_download_data_repairs_incomplete_week(tmp_path: Path, fake_week: str) -> None:
    """A partially extracted week (missing files) is completed by a new extraction."""
    make_week_folder(tmp_path, fake_week, n_train=1, n_test=0)
    calls: list[str] = []

    checks = download_data(tmp_path, [fake_week], downloader=zip_downloader(3, 2, calls))

    assert len(calls) == 1
    assert checks[0].ok


def test_download_data_raises_when_archive_is_incomplete(tmp_path: Path, fake_week: str) -> None:
    """If the extracted week still has the wrong counts, a clear error is raised."""
    calls: list[str] = []

    with pytest.raises(DataIntegrityError, match="after extraction"):
        download_data(tmp_path, [fake_week], downloader=zip_downloader(3, 1, calls))


def test_download_data_rejects_unknown_week(tmp_path: Path) -> None:
    """Requesting a week that is not part of the dataset raises before any download."""
    with pytest.raises(ValueError, match="unknown weeks"):
        download_data(tmp_path, ["111_days"])

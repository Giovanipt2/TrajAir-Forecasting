"""Download and integrity check of the TrajAir weeks (EXECUTION_PLAN step 0.2).

The four weeks used by the project (``7days1`` to ``7days4``) are fetched from the
KiltHub (figshare) article of the TrajAir dataset and unzipped into the data root,
which gives ``<data_root>/<week>/processed_data/{train,test}/*.txt``. Each week is
checked by counting its scene files; a week that already passes the check is never
downloaded again, so running the download on a complete machine only reports "OK".

Only the standard library is used: the archives are streamed with ``urllib`` and
extracted with ``zipfile``.
"""

import shutil
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

DEFAULT_DATA_ROOT = Path("data")
"""Data root used by the command line, relative to the working directory (the repository)."""

SPLITS: tuple[str, ...] = ("train", "test")
"""Official split folders inside each week's ``processed_data`` folder."""

SCENE_SUFFIX = ".txt"
"""File suffix of a scene file; any other file (for example ``.DS_Store``) is ignored."""

USER_AGENT = "trajair-forecasting"
"""Generic client name sent with download requests."""

DOWNLOAD_TIMEOUT_S = 60
"""Socket timeout of a download request, in seconds."""

_CHUNK_BYTES = 1 << 20


@dataclass(frozen=True)
class SceneCounts:
    """Number of scene files in the train and test folders of one week.

    Attributes:
        train: Number of scene files in ``processed_data/train``.
        test: Number of scene files in ``processed_data/test``.
    """

    train: int
    test: int


WEEK_URLS: dict[str, str] = {
    "7days1": "https://ndownloader.figshare.com/files/28625121",
    "7days2": "https://ndownloader.figshare.com/files/28625118",
    "7days3": "https://ndownloader.figshare.com/files/28625115",
    "7days4": "https://ndownloader.figshare.com/files/28625112",
}
"""Download URL of each week's archive (figshare file IDs of the KiltHub article)."""

EXPECTED_SCENE_COUNTS: dict[str, SceneCounts] = {
    "7days1": SceneCounts(train=233, test=111),
    "7days2": SceneCounts(train=155, test=48),
    "7days3": SceneCounts(train=115, test=62),
    "7days4": SceneCounts(train=141, test=62),
}
"""Expected scene-file counts of each week, used as the integrity check."""

WEEKS: tuple[str, ...] = tuple(WEEK_URLS)
"""The weeks used by the project, in order."""

Downloader = Callable[[str, Path], None]
"""Signature of a function that downloads a URL to a destination file."""


class DataIntegrityError(RuntimeError):
    """Raised when an archive is unusable or a week still fails the check after extraction."""


@dataclass(frozen=True)
class WeekCheck:
    """Result of the integrity check of one week.

    Attributes:
        week: Week name, for example ``"7days1"``.
        expected: Scene-file counts the week must have.
        found: Scene-file counts actually found on disk.
    """

    week: str
    expected: SceneCounts
    found: SceneCounts

    @property
    def ok(self) -> bool:
        """Whether the counts found on disk match the expected counts exactly."""
        return self.found == self.expected

    def describe(self) -> str:
        """Return a one-line, human-readable summary of the check.

        Returns:
            ``"<week>: OK (<n> train / <n> test)"`` when the check passes, otherwise
            a line giving the expected and found counts.
        """
        if self.ok:
            return f"{self.week}: OK ({self.found.train} train / {self.found.test} test)"
        return (
            f"{self.week}: expected {self.expected.train} train / {self.expected.test} test, "
            f"found {self.found.train} / {self.found.test}"
        )


def processed_dir(data_root: Path, week: str) -> Path:
    """Return the ``processed_data`` folder of a week.

    Args:
        data_root: Folder that contains the week folders.
        week: Week name, for example ``"7days1"``.

    Returns:
        ``<data_root>/<week>/processed_data``.
    """
    return data_root / week / "processed_data"


def count_scene_files(data_root: Path, week: str) -> SceneCounts:
    """Count the scene files in the train and test folders of a week.

    Only files ending in ``.txt`` directly inside each split folder are counted. A
    missing folder counts as zero files.

    Args:
        data_root: Folder that contains the week folders.
        week: Week name, for example ``"7days1"``.

    Returns:
        The number of scene files per split.
    """
    base = processed_dir(data_root, week)
    counts = {}
    for split in SPLITS:
        split_dir = base / split
        if split_dir.is_dir():
            counts[split] = sum(
                1 for path in split_dir.iterdir() if path.is_file() and path.suffix == SCENE_SUFFIX
            )
        else:
            counts[split] = 0
    return SceneCounts(**counts)


def check_week(data_root: Path, week: str, expected: SceneCounts | None = None) -> WeekCheck:
    """Check that a week has exactly the expected number of scene files.

    Args:
        data_root: Folder that contains the week folders.
        week: Week name, for example ``"7days1"``.
        expected: Counts to compare with; defaults to ``EXPECTED_SCENE_COUNTS[week]``.

    Returns:
        The expected and found counts of the week.

    Raises:
        KeyError: If ``expected`` is not given and the week is unknown.
    """
    if expected is None:
        expected = EXPECTED_SCENE_COUNTS[week]
    return WeekCheck(week=week, expected=expected, found=count_scene_files(data_root, week))


def download_file(url: str, dest: Path) -> None:
    """Download a URL to a file without leaving a partial file behind.

    The body is streamed to ``<dest>.part``, which is renamed to ``dest`` only once
    the transfer has completed.

    Args:
        url: Address to download (redirects are followed).
        dest: Destination file; its parent folder must exist.

    Raises:
        urllib.error.URLError: If the request fails (HTTP error, no network).
        TimeoutError: If the server stops answering for longer than the timeout.
    """
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with (
        urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_S) as response,
        part.open("wb") as out,
    ):
        shutil.copyfileobj(response, out, _CHUNK_BYTES)
    part.replace(dest)


def _is_week_member(name: str, week: str) -> bool:
    """Tell whether an archive entry is a safe path inside the week folder.

    Args:
        name: Entry name as stored in the archive.
        week: Week name the entry must start with.

    Returns:
        True for a relative POSIX path under ``<week>/`` with no ``..`` component
        and no backslash; False otherwise.
    """
    path = PurePosixPath(name)
    return (
        "\\" not in name
        and not path.is_absolute()
        and path.parts[:1] == (week,)
        and ".." not in path.parts
    )


def extract_week(zip_path: Path, data_root: Path, week: str) -> int:
    """Extract a week archive into the data root.

    Only entries under ``<week>/`` are extracted, so the result is always
    ``<data_root>/<week>/...``; any other entry is skipped. Existing files are
    overwritten, which repairs a previously interrupted extraction.

    Args:
        zip_path: Path of the downloaded archive.
        data_root: Folder that receives the week folder.
        week: Week name, for example ``"7days1"``.

    Returns:
        Number of archive entries extracted.

    Raises:
        DataIntegrityError: If the file is not a valid zip archive, or it has no
            entry under ``<week>/``.
    """
    try:
        with zipfile.ZipFile(zip_path) as archive:
            members = [info for info in archive.infolist() if _is_week_member(info.filename, week)]
            if not members:
                raise DataIntegrityError(f"{zip_path.name} has no entries under '{week}/'")
            archive.extractall(data_root, members=members)
    except zipfile.BadZipFile as error:
        raise DataIntegrityError(f"{zip_path.name} is not a valid zip archive: {error}") from error
    return len(members)


def ensure_week(data_root: Path, week: str, downloader: Downloader = download_file) -> WeekCheck:
    """Make sure one week is present and complete, downloading it only if needed.

    The archive is downloaded into a temporary folder inside ``data_root`` (removed
    afterwards), extracted, and the week is checked again.

    Args:
        data_root: Folder that contains, or will contain, the week folders.
        week: Week name, one of ``WEEKS``.
        downloader: Function used to download the archive (replaceable in tests).

    Returns:
        The passing check of the week.

    Raises:
        DataIntegrityError: If the archive is unusable or the week still fails the
            check after extraction (for example because of extra scene files).
        urllib.error.URLError: If the download fails.
    """
    check = check_week(data_root, week)
    if check.ok:
        print(check.describe())
        return check

    print(f"{check.describe()}; downloading {WEEK_URLS[week]}")
    data_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data_root, prefix=".download-") as tmp:
        zip_path = Path(tmp) / f"{week}.zip"
        downloader(WEEK_URLS[week], zip_path)
        extract_week(zip_path, data_root, week)

    check = check_week(data_root, week)
    if not check.ok:
        raise DataIntegrityError(
            f"{check.describe()} after extraction; "
            f"inspect or remove {data_root / week} and run again"
        )
    print(check.describe())
    return check


def download_data(
    data_root: Path = DEFAULT_DATA_ROOT,
    weeks: Iterable[str] = WEEKS,
    downloader: Downloader = download_file,
) -> list[WeekCheck]:
    """Download (if needed) and check every requested week.

    Args:
        data_root: Folder that contains, or will contain, the week folders.
        weeks: Weeks to process, in order; defaults to the four project weeks.
        downloader: Function used to download an archive (replaceable in tests).

    Returns:
        The passing check of each week, in the requested order.

    Raises:
        ValueError: If a requested week is not one of ``WEEKS``.
        DataIntegrityError: If a week cannot be made complete.
        urllib.error.URLError: If a download fails.
    """
    weeks = list(weeks)
    unknown = [week for week in weeks if week not in WEEK_URLS]
    if unknown:
        raise ValueError(f"unknown weeks {unknown}; expected some of {list(WEEK_URLS)}")
    return [ensure_week(data_root, week, downloader) for week in weeks]

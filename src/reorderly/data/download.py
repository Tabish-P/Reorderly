"""Download, extract, and SHA-256 verify the raw UCI Online Retail II workbook."""

from __future__ import annotations

import hashlib
import http.client
import os
import shutil
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from reorderly.data.config import DEFAULT_DATASET_CONFIG, DatasetConfig

UrlOpener = Callable[[str, float], AbstractContextManager[BinaryIO]]


class DataPipelineError(Exception):
    """Base error for expected operational failures in the data pipeline."""


class DownloadError(DataPipelineError):
    """Raised when downloading or unpacking the raw dataset archive fails."""


class ChecksumMismatchError(DataPipelineError):
    """Raised when a file's SHA-256 digest does not match the pinned digest."""

    def __init__(self, path: Path, expected: str, actual: str) -> None:
        self.path = path
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"SHA-256 mismatch for {path}:\n"
            f"  expected: {expected}\n"
            f"  actual:   {actual}\n"
            "If this is an existing local file that was modified or corrupted, "
            "remove it and re-run `make data`."
        )


@dataclass(frozen=True)
class DownloadResult:
    """Outcome of ensuring the verified raw Excel workbook is available locally."""

    xlsx_path: Path
    sha256: str
    downloaded: bool
    size_bytes: int


def compute_sha256(path: Path) -> str:
    """Compute the lowercase hex SHA-256 digest of a file via streaming reads."""
    with path.open("rb") as file_obj:
        return hashlib.file_digest(file_obj, "sha256").hexdigest()


def verify_sha256(path: Path, expected_sha256: str) -> str:
    """Verify a file's SHA-256 digest, raising ChecksumMismatchError on mismatch."""
    expected = expected_sha256.strip().lower()
    actual = compute_sha256(path)
    if actual != expected:
        raise ChecksumMismatchError(path=path, expected=expected, actual=actual)
    return actual


def _default_urlopen(url: str, timeout: float) -> AbstractContextManager[BinaryIO]:
    """Open an HTTP(S) URL using the Python standard library."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise DownloadError(
            f"Unsupported URL scheme {parsed.scheme!r} in {url!r}; "
            "expected 'http' or 'https'."
        )
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "reorderly-data-pipeline/0.1"},
    )
    response: AbstractContextManager[BinaryIO] = urllib.request.urlopen(
        request,
        timeout=timeout,
    )
    return response


def _download_to_path(
    url: str,
    dest: Path,
    timeout: float,
    opener: UrlOpener,
) -> None:
    """Stream bytes from `url` into `dest`."""
    try:
        with opener(url, timeout) as response, dest.open("wb") as out_file:
            shutil.copyfileobj(response, out_file)
    except urllib.error.HTTPError as exc:
        raise DownloadError(
            f"HTTP {exc.code} while downloading {url}: {exc.reason}"
        ) from exc
    except urllib.error.URLError as exc:
        raise DownloadError(
            f"Network error while downloading {url}: {exc.reason}"
        ) from exc
    except TimeoutError as exc:
        raise DownloadError(
            f"Timed out after {timeout:.0f}s while downloading {url}"
        ) from exc
    except http.client.HTTPException as exc:
        # IncompleteRead, RemoteDisconnected, and other mid-stream protocol
        # failures. RemoteDisconnected is also an OSError, so this must come
        # before the OSError handler.
        raise DownloadError(
            f"HTTP protocol error while downloading {url}: {exc}"
        ) from exc
    except OSError as exc:
        raise DownloadError(f"I/O error while downloading {url}: {exc}") from exc


def _extract_zip_member(zip_path: Path, member_name: str, dest: Path) -> None:
    """Extract a single named file from a zip archive safely without extractall."""
    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            if member_name not in archive.namelist():
                available = ", ".join(archive.namelist()) or "<empty archive>"
                raise DownloadError(
                    f"Expected {member_name!r} inside downloaded zip, "
                    f"found: {available}"
                )
            with archive.open(member_name, "r") as src, dest.open("wb") as out_file:
                shutil.copyfileobj(src, out_file)
    except zipfile.BadZipFile as exc:
        raise DownloadError(
            f"Downloaded file {zip_path} is not a valid zip archive: {exc}"
        ) from exc


def _unlink_if_exists(path: Path | None) -> None:
    """Best-effort cleanup of a temporary file."""
    if path is not None and path.exists():
        path.unlink()


def ensure_raw_dataset(
    config: DatasetConfig = DEFAULT_DATASET_CONFIG,
    *,
    opener: UrlOpener | None = None,
) -> DownloadResult:
    """Ensure the pinned UCI Excel workbook exists locally and matches SHA-256.

    - If the workbook already exists and matches `config.expected_sha256`,
      returns immediately with `downloaded=False` (idempotent rerun).
    - If the workbook already exists with a different checksum, raises
      `ChecksumMismatchError` rather than silently overwriting it.
    - Otherwise downloads the zip, extracts the workbook into a temporary file
      in `config.raw_dir`, verifies its SHA-256, and atomically moves it into
      place. Temporary files are always cleaned up on failure.
    """
    xlsx_path = config.xlsx_path
    if xlsx_path.exists():
        digest = verify_sha256(xlsx_path, config.expected_sha256)
        return DownloadResult(
            xlsx_path=xlsx_path,
            sha256=digest,
            downloaded=False,
            size_bytes=xlsx_path.stat().st_size,
        )

    config.raw_dir.mkdir(parents=True, exist_ok=True)
    active_opener = opener if opener is not None else _default_urlopen

    tmp_zip: Path | None = None
    tmp_xlsx: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=config.raw_dir,
            prefix=".download-",
            suffix=".zip",
            delete=False,
        ) as zip_handle:
            tmp_zip = Path(zip_handle.name)

        _download_to_path(
            url=config.zip_url,
            dest=tmp_zip,
            timeout=config.download_timeout_seconds,
            opener=active_opener,
        )

        with tempfile.NamedTemporaryFile(
            dir=config.raw_dir,
            prefix=".extract-",
            suffix=".xlsx",
            delete=False,
        ) as xlsx_handle:
            tmp_xlsx = Path(xlsx_handle.name)

        _extract_zip_member(tmp_zip, config.xlsx_filename, tmp_xlsx)
        digest = verify_sha256(tmp_xlsx, config.expected_sha256)
        os.replace(tmp_xlsx, xlsx_path)
        tmp_xlsx = None  # Ownership transferred to xlsx_path.

        return DownloadResult(
            xlsx_path=xlsx_path,
            sha256=digest,
            downloaded=True,
            size_bytes=xlsx_path.stat().st_size,
        )
    finally:
        _unlink_if_exists(tmp_zip)
        _unlink_if_exists(tmp_xlsx)

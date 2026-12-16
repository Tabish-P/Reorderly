"""Fixture-based unit tests for raw dataset download, verification, and loading."""

from __future__ import annotations

import datetime as dt
import http.client
import io
import sqlite3
import urllib.error
import zipfile
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any, BinaryIO

import openpyxl
import pytest

from reorderly.data import (
    DEFAULT_DATASET_CONFIG,
    ChecksumMismatchError,
    DatasetConfig,
    DownloadError,
    SchemaError,
    build_raw_database,
    compute_sha256,
    ensure_raw_dataset,
    load_raw_to_sqlite,
)
from reorderly.data.cli import main

HEADERS = list(DEFAULT_DATASET_CONFIG.expected_columns)


def _create_sample_workbook(
    path: Path,
    sheets: dict[str, list[list[Any]]] | None = None,
) -> Path:
    """Create a small synthetic Excel workbook matching UCI Online Retail II."""
    workbook = openpyxl.Workbook()
    default_sheet = workbook.active
    assert default_sheet is not None
    workbook.remove(default_sheet)

    if sheets is None:
        overlap_row = [
            536365,
            "85123A",
            "WHITE HANGING HEART T-LIGHT HOLDER",
            6,
            dt.datetime(2010, 12, 1, 8, 26, 0),
            2.55,
            17850.0,
            "United Kingdom",
        ]
        sheets = {
            "Year 2009-2010": [
                HEADERS,
                [
                    489434,
                    85048,
                    "15CM CHRISTMAS GLASS BALL 20 LIGHTS",
                    12,
                    dt.datetime(2009, 12, 1, 7, 45, 0),
                    6.95,
                    13085.0,
                    "United Kingdom",
                ],
                [
                    "C489449",
                    "22087",
                    "PAPER BUNTING WHITE LACE",
                    -12,
                    dt.datetime(2009, 12, 1, 10, 33, 0),
                    2.95,
                    None,
                    "United Kingdom",
                ],
                overlap_row,
                [None, None, None, None, None, None, None, None],
            ],
            "Year 2010-2011": [
                HEADERS,
                overlap_row,
                [
                    "A563185",
                    "B",
                    None,
                    1,
                    dt.datetime(2011, 8, 12, 14, 50, 0),
                    -11062.06,
                    None,
                    "United Kingdom",
                ],
            ],
        }

    for sheet_name, rows in sheets.items():
        ws = workbook.create_sheet(title=sheet_name)
        for row in rows:
            ws.append(row)

    workbook.save(path)
    workbook.close()
    return path


def _zip_bytes(entries: dict[str, bytes]) -> bytes:
    """Pack named byte payloads into an in-memory zip archive."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def _bytes_opener(payload: bytes) -> Any:
    """Return a fake UrlOpener yielding `payload` as a binary stream."""

    def _open(url: str, timeout: float) -> AbstractContextManager[BinaryIO]:
        del url, timeout
        return nullcontext(io.BytesIO(payload))

    return _open


def _failing_opener(exc: Exception) -> Any:
    """Return a fake UrlOpener that always raises `exc`."""

    def _open(url: str, timeout: float) -> AbstractContextManager[BinaryIO]:
        del url, timeout
        raise exc

    return _open


def _build_fixture_bundle(tmp_path: Path) -> tuple[DatasetConfig, bytes, str]:
    """Create a synthetic workbook, its zip bytes, SHA-256, and test DatasetConfig."""
    source_xlsx = _create_sample_workbook(tmp_path / "fixture_source.xlsx")
    xlsx_bytes = source_xlsx.read_bytes()
    expected_sha = compute_sha256(source_xlsx)
    zip_payload = _zip_bytes({DEFAULT_DATASET_CONFIG.xlsx_filename: xlsx_bytes})

    config = DatasetConfig(
        raw_dir=tmp_path / "raw",
        db_path=tmp_path / "reorderly.db",
        expected_sha256=expected_sha,
    )
    return config, zip_payload, expected_sha


def test_ensure_raw_dataset_downloads_extracts_and_verifies(tmp_path: Path) -> None:
    config, zip_payload, expected_sha = _build_fixture_bundle(tmp_path)

    result = ensure_raw_dataset(config, opener=_bytes_opener(zip_payload))

    assert result.downloaded is True
    assert result.sha256 == expected_sha
    assert result.xlsx_path == config.xlsx_path
    assert config.xlsx_path.exists()
    # Only the verified workbook remains; temporary download/extract files are cleaned.
    assert [p.name for p in config.raw_dir.iterdir()] == [config.xlsx_filename]


def test_ensure_raw_dataset_skips_download_when_checksum_matches(
    tmp_path: Path,
) -> None:
    config, zip_payload, expected_sha = _build_fixture_bundle(tmp_path)
    first = ensure_raw_dataset(config, opener=_bytes_opener(zip_payload))
    assert first.downloaded is True

    # Second run must not touch the network opener at all.
    second = ensure_raw_dataset(
        config,
        opener=_failing_opener(AssertionError("Network should not be called on rerun")),
    )
    assert second.downloaded is False
    assert second.sha256 == expected_sha


def test_ensure_raw_dataset_fails_loudly_on_corrupted_existing_file(
    tmp_path: Path,
) -> None:
    config, _, expected_sha = _build_fixture_bundle(tmp_path)
    config.raw_dir.mkdir(parents=True, exist_ok=True)
    config.xlsx_path.write_bytes(b"corrupted local workbook")

    with pytest.raises(ChecksumMismatchError) as exc_info:
        ensure_raw_dataset(
            config,
            opener=_failing_opener(AssertionError("Must not silently re-download")),
        )

    assert exc_info.value.expected == expected_sha
    assert exc_info.value.actual != expected_sha
    assert "SHA-256 mismatch" in str(exc_info.value)


def test_ensure_raw_dataset_fails_on_downloaded_checksum_mismatch(
    tmp_path: Path,
) -> None:
    config, zip_payload, _ = _build_fixture_bundle(tmp_path)
    wrong_config = DatasetConfig(
        raw_dir=config.raw_dir,
        db_path=config.db_path,
        expected_sha256="0" * 64,
    )

    with pytest.raises(ChecksumMismatchError):
        ensure_raw_dataset(wrong_config, opener=_bytes_opener(zip_payload))

    assert not wrong_config.xlsx_path.exists()
    assert list(wrong_config.raw_dir.iterdir()) == []


def test_ensure_raw_dataset_reports_network_and_http_errors(tmp_path: Path) -> None:
    config, _, _ = _build_fixture_bundle(tmp_path)

    with pytest.raises(DownloadError, match="Network error"):
        ensure_raw_dataset(
            config,
            opener=_failing_opener(urllib.error.URLError("DNS lookup failed")),
        )

    http_err = urllib.error.HTTPError(
        url=config.zip_url,
        code=503,
        msg="Service Unavailable",
        hdrs=None,  # type: ignore[arg-type]
        fp=None,
    )
    with pytest.raises(DownloadError, match="HTTP 503"):
        ensure_raw_dataset(config, opener=_failing_opener(http_err))

    assert not config.xlsx_path.exists()
    assert list(config.raw_dir.iterdir()) == []


def test_ensure_raw_dataset_wraps_http_protocol_errors(tmp_path: Path) -> None:
    config, _, _ = _build_fixture_bundle(tmp_path)

    incomplete = http.client.IncompleteRead(partial=b"partial", expected=64)
    with pytest.raises(DownloadError, match="HTTP protocol error"):
        ensure_raw_dataset(config, opener=_failing_opener(incomplete))

    # RemoteDisconnected is an OSError as well as an HTTPException. It must
    # surface as a protocol error, not as a generic I/O error.
    remote_closed = http.client.RemoteDisconnected("remote end closed connection")
    with pytest.raises(DownloadError, match="HTTP protocol error"):
        ensure_raw_dataset(config, opener=_failing_opener(remote_closed))

    assert not config.xlsx_path.exists()
    assert list(config.raw_dir.iterdir()) == []


def test_ensure_raw_dataset_rejects_bad_zip_and_missing_member(tmp_path: Path) -> None:
    config, _, _ = _build_fixture_bundle(tmp_path)

    with pytest.raises(DownloadError, match="not a valid zip archive"):
        ensure_raw_dataset(config, opener=_bytes_opener(b"not a zip"))

    wrong_member_zip = _zip_bytes({"other_file.xlsx": b"hello"})
    with pytest.raises(DownloadError, match="Expected 'online_retail_II.xlsx'"):
        ensure_raw_dataset(config, opener=_bytes_opener(wrong_member_zip))


def test_load_raw_to_sqlite_preserves_both_sheets_and_quirks_untouched(
    tmp_path: Path,
) -> None:
    source_xlsx = _create_sample_workbook(tmp_path / "sample.xlsx")
    config = DatasetConfig(raw_dir=tmp_path, db_path=tmp_path / "reorderly.db")

    load_result = load_raw_to_sqlite(source_xlsx, config)

    assert load_result.total_rows == 5
    assert load_result.total_blank_rows_skipped == 1
    assert [
        (s.sheet_name, s.row_count, s.blank_rows_skipped) for s in load_result.sheets
    ] == [
        ("Year 2009-2010", 3, 1),
        ("Year 2010-2011", 2, 0),
    ]

    with sqlite3.connect(config.db_path) as conn:
        rows = conn.execute(
            """
            SELECT source_sheet, source_row, invoice, stock_code, description,
                   quantity, invoice_date, price, customer_id, country
            FROM raw_lines
            ORDER BY source_sheet, source_row
            """
        ).fetchall()

    assert rows == [
        (
            "Year 2009-2010",
            2,
            "489434",
            "85048",
            "15CM CHRISTMAS GLASS BALL 20 LIGHTS",
            12,
            "2009-12-01 07:45:00",
            6.95,
            "13085",
            "United Kingdom",
        ),
        (
            "Year 2009-2010",
            3,
            "C489449",
            "22087",
            "PAPER BUNTING WHITE LACE",
            -12,
            "2009-12-01 10:33:00",
            2.95,
            None,
            "United Kingdom",
        ),
        (
            "Year 2009-2010",
            4,
            "536365",
            "85123A",
            "WHITE HANGING HEART T-LIGHT HOLDER",
            6,
            "2010-12-01 08:26:00",
            2.55,
            "17850",
            "United Kingdom",
        ),
        (
            "Year 2010-2011",
            2,
            "536365",
            "85123A",
            "WHITE HANGING HEART T-LIGHT HOLDER",
            6,
            "2010-12-01 08:26:00",
            2.55,
            "17850",
            "United Kingdom",
        ),
        (
            "Year 2010-2011",
            3,
            "A563185",
            "B",
            None,
            1,
            "2011-08-12 14:50:00",
            -11062.06,
            None,
            "United Kingdom",
        ),
    ]


def test_load_raw_to_sqlite_rejects_missing_sheet_and_missing_column(
    tmp_path: Path,
) -> None:
    config = DatasetConfig(raw_dir=tmp_path, db_path=tmp_path / "reorderly.db")

    missing_sheet_xlsx = _create_sample_workbook(
        tmp_path / "missing_sheet.xlsx",
        sheets={"Year 2009-2010": [HEADERS]},
    )
    with pytest.raises(SchemaError, match="missing expected sheets"):
        load_raw_to_sqlite(missing_sheet_xlsx, config)
    assert not config.db_path.exists()

    missing_col_xlsx = _create_sample_workbook(
        tmp_path / "missing_col.xlsx",
        sheets={
            "Year 2009-2010": [HEADERS[:-1]],
            "Year 2010-2011": [HEADERS],
        },
    )
    with pytest.raises(SchemaError, match="missing expected columns"):
        load_raw_to_sqlite(missing_col_xlsx, config)
    assert not config.db_path.exists()


def test_load_raw_to_sqlite_rejects_invalid_numeric_cells(tmp_path: Path) -> None:
    config = DatasetConfig(raw_dir=tmp_path, db_path=tmp_path / "reorderly.db")
    bad_qty_xlsx = _create_sample_workbook(
        tmp_path / "bad_qty.xlsx",
        sheets={
            "Year 2009-2010": [
                HEADERS,
                [
                    "489434",
                    "85048",
                    "ITEM",
                    True,
                    dt.datetime(2009, 12, 1, 7, 45, 0),
                    6.95,
                    13085,
                    "United Kingdom",
                ],
            ],
            "Year 2010-2011": [HEADERS],
        },
    )
    with pytest.raises(SchemaError, match="Unexpected boolean"):
        load_raw_to_sqlite(bad_qty_xlsx, config)


def test_build_raw_database_is_idempotent_and_rebuilds_identically(
    tmp_path: Path,
) -> None:
    config, zip_payload, _ = _build_fixture_bundle(tmp_path)

    first = build_raw_database(config, opener=_bytes_opener(zip_payload))
    assert first.download.downloaded is True
    assert first.raw_load.total_rows == 5

    with sqlite3.connect(config.db_path) as conn:
        rows_after_first = conn.execute(
            "SELECT * FROM raw_lines ORDER BY source_sheet, source_row"
        ).fetchall()

    second = build_raw_database(
        config,
        opener=_failing_opener(AssertionError("Second run must skip download")),
    )
    assert second.download.downloaded is False
    assert second.raw_load.total_rows == 5

    with sqlite3.connect(config.db_path) as conn:
        rows_after_second = conn.execute(
            "SELECT * FROM raw_lines ORDER BY source_sheet, source_row"
        ).fetchall()

    assert rows_after_second == rows_after_first


def test_cli_returns_nonzero_on_checksum_mismatch(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / DEFAULT_DATASET_CONFIG.xlsx_filename).write_bytes(b"wrong bytes")
    db_path = tmp_path / "out.db"

    exit_code = main(["--raw-dir", str(raw_dir), "--db-path", str(db_path)])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "SHA-256 mismatch" in captured.err
    assert not db_path.exists()


def test_cli_returns_nonzero_on_os_and_sqlite_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_dir = tmp_path / "raw"
    db_path = tmp_path / "out.db"
    args = ["--raw-dir", str(raw_dir), "--db-path", str(db_path)]

    def _raise_os(*_args: object, **_kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("reorderly.data.cli.build_database", _raise_os)
    exit_code = main(args)
    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert captured.err == "Error: disk full\n"
    assert "Traceback" not in captured.err
    assert not db_path.exists()

    def _raise_sqlite(*_args: object, **_kwargs: object) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr("reorderly.data.cli.build_database", _raise_sqlite)
    exit_code = main(args)
    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert captured.err == "Error: database is locked\n"
    assert "Traceback" not in captured.err
    assert not db_path.exists()

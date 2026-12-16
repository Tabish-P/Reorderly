"""Load raw UCI Online Retail II Excel sheets untouched into SQLite.

``customer_id`` (workbook column ``Customer ID``) and ``invoice_date``
(workbook column ``InvoiceDate``) are stored as text. Customer IDs are
normalized, so a numeric cell such as ``13085.0`` is stored as ``"13085"``.
Invoice dates are stored as ISO 8601 text (for example
``"2009-12-01 07:45:00"``). Downstream code should treat both columns as
text, not as floats or datetime objects.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import os
import sqlite3
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import openpyxl

from reorderly.data.config import DEFAULT_DATASET_CONFIG, DatasetConfig
from reorderly.data.download import DataPipelineError

BATCH_SIZE = 10_000

CREATE_RAW_LINES_SQL = """
CREATE TABLE raw_lines (
    source_sheet TEXT NOT NULL,
    source_row INTEGER NOT NULL,
    invoice TEXT,
    stock_code TEXT,
    description TEXT,
    quantity INTEGER,
    invoice_date TEXT,
    price REAL,
    customer_id TEXT,
    country TEXT,
    PRIMARY KEY (source_sheet, source_row)
)
"""

INSERT_RAW_LINE_SQL = """
INSERT INTO raw_lines (
    source_sheet,
    source_row,
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    price,
    customer_id,
    country
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

RawRowTuple = tuple[
    str,
    int,
    str | None,
    str | None,
    str | None,
    int | None,
    str | None,
    float | None,
    str | None,
    str | None,
]


class SchemaError(DataPipelineError):
    """Raised when the workbook is missing expected sheets, columns, or types."""


@dataclass
class _BlankSkipCount:
    """Mutable tally of all-blank worksheet rows skipped while streaming."""

    value: int = 0


@dataclass(frozen=True)
class SheetLoadStats:
    """Rows loaded from one worksheet, plus all-blank rows that were skipped."""

    sheet_name: str
    row_count: int
    blank_rows_skipped: int


@dataclass(frozen=True)
class RawLoadResult:
    """Summary returned after rebuilding the raw_lines SQLite table."""

    db_path: Path
    sheets: tuple[SheetLoadStats, ...]

    @property
    def total_rows(self) -> int:
        """Total raw rows loaded across all configured sheets."""
        return sum(sheet.row_count for sheet in self.sheets)

    @property
    def total_blank_rows_skipped(self) -> int:
        """All-blank worksheet rows skipped across all configured sheets."""
        return sum(sheet.blank_rows_skipped for sheet in self.sheets)


def _as_identifier_text(value: Any) -> str | None:
    """Convert an Excel ID cell (Invoice, StockCode, Customer ID) to clean text."""
    if value is None:
        return None
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return str(value)
    return str(value)


def _as_text(value: Any) -> str | None:
    """Convert a free-text Excel cell (Description, Country) to text or None."""
    if value is None:
        return None
    return str(value)


def _as_int(value: Any, *, column: str, sheet: str, row_num: int) -> int | None:
    """Convert an Excel integer cell (Quantity), rejecting non-numeric values."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise SchemaError(
            f"Unexpected boolean {value!r} in column {column!r} "
            f"(sheet={sheet!r}, row={row_num})"
        )
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    try:
        return int(str(value).strip())
    except ValueError as exc:
        raise SchemaError(
            f"Expected integer in column {column!r}, got {value!r} "
            f"(sheet={sheet!r}, row={row_num})"
        ) from exc


def _as_float(value: Any, *, column: str, sheet: str, row_num: int) -> float | None:
    """Convert an Excel numeric cell (Price), rejecting non-numeric values."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise SchemaError(
            f"Unexpected boolean {value!r} in column {column!r} "
            f"(sheet={sheet!r}, row={row_num})"
        )
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except ValueError as exc:
        raise SchemaError(
            f"Expected float in column {column!r}, got {value!r} "
            f"(sheet={sheet!r}, row={row_num})"
        ) from exc


def _as_iso_datetime(
    value: Any,
    *,
    sheet: str,
    row_num: int,
) -> str | None:
    """Convert an Excel datetime cell into sortable ISO-8601 text."""
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        return value.isoformat(sep=" ", timespec="seconds")
    if isinstance(value, dt.date):
        return value.isoformat()
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    raise SchemaError(
        f"Expected datetime in column 'InvoiceDate', got {value!r} "
        f"(sheet={sheet!r}, row={row_num})"
    )


def _build_column_index(
    header_row: tuple[Any, ...],
    expected_columns: tuple[str, ...],
    sheet_name: str,
) -> dict[str, int]:
    """Validate workbook headers and map each expected column name to its index."""
    headers = [str(cell).strip() if cell is not None else "" for cell in header_row]
    index_by_name = {name: idx for idx, name in enumerate(headers) if name}
    missing = [col for col in expected_columns if col not in index_by_name]
    if missing:
        raise SchemaError(
            f"Sheet {sheet_name!r} is missing expected columns {missing}; "
            f"found headers: {headers}"
        )
    return {col: index_by_name[col] for col in expected_columns}


def _iter_sheet_rows(
    workbook: openpyxl.Workbook,
    sheet_name: str,
    expected_columns: tuple[str, ...],
    blank_skip_count: _BlankSkipCount,
) -> Iterator[RawRowTuple]:
    """Stream validated raw row tuples from one Excel worksheet."""
    worksheet = workbook[sheet_name]
    rows_iter = worksheet.iter_rows(values_only=True)

    header_row = next(rows_iter, None)
    if header_row is None:
        raise SchemaError(f"Sheet {sheet_name!r} is empty (no header row found).")

    col_idx = _build_column_index(header_row, expected_columns, sheet_name)
    idx_invoice = col_idx["Invoice"]
    idx_stock = col_idx["StockCode"]
    idx_desc = col_idx["Description"]
    idx_qty = col_idx["Quantity"]
    idx_date = col_idx["InvoiceDate"]
    idx_price = col_idx["Price"]
    idx_customer = col_idx["Customer ID"]
    idx_country = col_idx["Country"]

    # Excel rows are 1-indexed; row 1 is the header, so data begins at row 2.
    for row_num, raw_row in enumerate(rows_iter, start=2):
        if all(cell is None for cell in raw_row):
            blank_skip_count.value += 1
            continue

        def cell(index: int, row: tuple[Any, ...] = raw_row) -> Any:
            return row[index] if index < len(row) else None

        yield (
            sheet_name,
            row_num,
            _as_identifier_text(cell(idx_invoice)),
            _as_identifier_text(cell(idx_stock)),
            _as_text(cell(idx_desc)),
            _as_int(
                cell(idx_qty),
                column="Quantity",
                sheet=sheet_name,
                row_num=row_num,
            ),
            _as_iso_datetime(
                cell(idx_date),
                sheet=sheet_name,
                row_num=row_num,
            ),
            _as_float(
                cell(idx_price),
                column="Price",
                sheet=sheet_name,
                row_num=row_num,
            ),
            _as_identifier_text(cell(idx_customer)),
            _as_text(cell(idx_country)),
        )


def populate_raw_lines(
    conn: sqlite3.Connection,
    xlsx_path: Path,
    config: DatasetConfig = DEFAULT_DATASET_CONFIG,
) -> tuple[SheetLoadStats, ...]:
    """Validate workbook sheets/headers and load all raw rows into `conn`."""
    if not xlsx_path.exists():
        raise FileNotFoundError(f"Raw Excel workbook not found: {xlsx_path}")

    workbook = openpyxl.load_workbook(
        filename=xlsx_path,
        read_only=True,
        data_only=True,
    )
    with contextlib.closing(workbook):
        missing_sheets = [
            name for name in config.sheet_names if name not in workbook.sheetnames
        ]
        if missing_sheets:
            raise SchemaError(
                f"Workbook {xlsx_path} is missing expected sheets "
                f"{missing_sheets}; found: {workbook.sheetnames}"
            )

        conn.execute("DROP TABLE IF EXISTS raw_lines")
        conn.execute(CREATE_RAW_LINES_SQL)

        sheet_stats: list[SheetLoadStats] = []
        for sheet_name in config.sheet_names:
            count = 0
            blank_skip_count = _BlankSkipCount()
            batch: list[RawRowTuple] = []
            for row_tuple in _iter_sheet_rows(
                workbook=workbook,
                sheet_name=sheet_name,
                expected_columns=config.expected_columns,
                blank_skip_count=blank_skip_count,
            ):
                batch.append(row_tuple)
                if len(batch) >= BATCH_SIZE:
                    conn.executemany(INSERT_RAW_LINE_SQL, batch)
                    count += len(batch)
                    batch.clear()
            if batch:
                conn.executemany(INSERT_RAW_LINE_SQL, batch)
                count += len(batch)
                batch.clear()
            sheet_stats.append(
                SheetLoadStats(
                    sheet_name=sheet_name,
                    row_count=count,
                    blank_rows_skipped=blank_skip_count.value,
                )
            )

    return tuple(sheet_stats)


def load_raw_to_sqlite(
    xlsx_path: Path,
    config: DatasetConfig = DEFAULT_DATASET_CONFIG,
) -> RawLoadResult:
    """Rebuild the SQLite database from scratch with untouched raw_lines rows.

    Builds into a temporary database file in the target directory and atomically
    replaces `config.db_path` once all sheets have been validated and loaded.
    """
    if not xlsx_path.exists():
        raise FileNotFoundError(f"Raw Excel workbook not found: {xlsx_path}")

    config.db_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_db: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=config.db_path.parent,
            prefix=".build-",
            suffix=".db",
            delete=False,
        ) as db_handle:
            tmp_db = Path(db_handle.name)

        with contextlib.closing(sqlite3.connect(tmp_db)) as conn, conn:
            sheet_stats = populate_raw_lines(conn, xlsx_path, config)

        os.replace(tmp_db, config.db_path)
        tmp_db = None

        return RawLoadResult(
            db_path=config.db_path,
            sheets=sheet_stats,
        )
    finally:
        if tmp_db is not None and tmp_db.exists():
            tmp_db.unlink()

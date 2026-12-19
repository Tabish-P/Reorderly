"""End-to-end orchestration for verified ingestion, cleaning, and aggregation."""

from __future__ import annotations

import contextlib
import os
import sqlite3
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from reorderly.data.aggregate import AggregateSummary, build_aggregates
from reorderly.data.clean import CleaningSummary, clean_raw_lines
from reorderly.data.config import DEFAULT_DATASET_CONFIG, DatasetConfig
from reorderly.data.download import DownloadResult, UrlOpener, ensure_raw_dataset
from reorderly.data.mistaken_orders import MistakenOrderSummary, flag_mistaken_orders
from reorderly.data.raw_loader import (
    RawLoadResult,
    load_raw_to_sqlite,
    populate_raw_lines,
)
from reorderly.data.report import write_data_quality_report


@dataclass(frozen=True)
class PipelineResult:
    """Combined outcome of raw download verification and SQLite loading."""

    download: DownloadResult
    raw_load: RawLoadResult
    elapsed_seconds: float


@dataclass(frozen=True)
class FullPipelineResult:
    """Outcome of the full `make data` pipeline (raw, clean, aggregates, report)."""

    download: DownloadResult
    raw_load: RawLoadResult
    cleaning: CleaningSummary
    mistaken_orders: MistakenOrderSummary
    aggregates: AggregateSummary
    report_path: Path
    elapsed_seconds: float


def build_raw_database(
    config: DatasetConfig = DEFAULT_DATASET_CONFIG,
    *,
    opener: UrlOpener | None = None,
) -> PipelineResult:
    """Ensure the verified raw workbook exists and rebuild SQLite raw_lines."""
    started = time.perf_counter()
    download = ensure_raw_dataset(config, opener=opener)
    raw_load = load_raw_to_sqlite(download.xlsx_path, config)
    elapsed = time.perf_counter() - started
    return PipelineResult(
        download=download,
        raw_load=raw_load,
        elapsed_seconds=elapsed,
    )


def build_database(
    config: DatasetConfig = DEFAULT_DATASET_CONFIG,
    *,
    opener: UrlOpener | None = None,
) -> FullPipelineResult:
    """Run the full idempotent data pipeline atomically.

    1. Verify or download+extract the pinned UCI Excel workbook.
    2. Build all five SQLite tables (`raw_lines`, `sales_lines`, `calendar_days`,
       `daily_sku_sales`, `weekly_sku_sales`) inside a single temporary database
       file and atomically replace `config.db_path`. Mistaken order/cancel pairs
       are flagged on `sales_lines` after cleaning and before aggregation.
    3. Atomically write `config.report_path` (`data/data_quality_report.md`).
    """
    started = time.perf_counter()
    download = ensure_raw_dataset(config, opener=opener)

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
            sheets = populate_raw_lines(conn, download.xlsx_path, config)
            raw_load = RawLoadResult(db_path=config.db_path, sheets=sheets)
            cleaning = clean_raw_lines(conn, config)
            mistaken_orders = flag_mistaken_orders(conn, config)
            aggregates = build_aggregates(conn, config)

        os.replace(tmp_db, config.db_path)
        tmp_db = None
    finally:
        if tmp_db is not None and tmp_db.exists():
            tmp_db.unlink()

    report_path = write_data_quality_report(
        download=download,
        raw_load=raw_load,
        cleaning=cleaning,
        mistaken_orders=mistaken_orders,
        aggregates=aggregates,
        config=config,
    )
    elapsed = time.perf_counter() - started
    return FullPipelineResult(
        download=download,
        raw_load=raw_load,
        cleaning=cleaning,
        mistaken_orders=mistaken_orders,
        aggregates=aggregates,
        report_path=report_path,
        elapsed_seconds=elapsed,
    )

"""Command-line interface for `make data` (`python -m reorderly.data`)."""

from __future__ import annotations

import argparse
import sqlite3
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from reorderly.data.config import DEFAULT_DATASET_CONFIG
from reorderly.data.download import DataPipelineError
from reorderly.data.pipeline import build_database


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m reorderly.data",
        description=(
            "Download, SHA-256 verify, load, clean, aggregate, and report on "
            "UCI Online Retail II into SQLite."
        ),
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_DATASET_CONFIG.raw_dir,
        help="Directory for the verified raw workbook (default: data/raw).",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DATASET_CONFIG.db_path,
        help="Output SQLite database path (default: data/reorderly.db).",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=DEFAULT_DATASET_CONFIG.report_path,
        help=(
            "Output Markdown data-quality report path "
            "(default: data/data_quality_report.md)."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the full data pipeline and return a shell exit code."""
    args = _build_parser().parse_args(argv)
    config = replace(
        DEFAULT_DATASET_CONFIG,
        raw_dir=args.raw_dir,
        db_path=args.db_path,
        report_path=args.report_path,
    )

    try:
        result = build_database(config)
    except (DataPipelineError, OSError, sqlite3.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    action = (
        "Downloaded and verified"
        if result.download.downloaded
        else "Verified existing file (skipped download)"
    )
    size_mb = result.download.size_bytes / (1024 * 1024)
    cal = result.aggregates.calendar

    print(f"{action}: {result.download.xlsx_path} ({size_mb:.2f} MiB)")
    print(f"SHA-256: {result.download.sha256}")
    for sheet in result.raw_load.sheets:
        print(f"  - {sheet.sheet_name}: {sheet.row_count:,} raw rows")
    print(
        f"Cleaned {result.cleaning.raw_rows:,} raw_lines -> "
        f"{result.cleaning.final_sales_rows:,} sales_lines "
        f"({result.cleaning.final_sales_units:,} units, "
        f"{result.cleaning.distinct_skus:,} SKUs; "
        f"returns_policy={result.cleaning.returns_policy})"
    )
    print(
        f"Mistaken orders: {result.mistaken_orders.pair_count:,} pairs, "
        f"{result.mistaken_orders.units_excluded:,} units flagged "
        f"(applied={result.mistaken_orders.applied})"
    )
    print(
        f"Calendar ({cal.start_date}..{cal.end_date}): "
        f"{cal.open_days:,} open, {cal.closed_saturday_days:,} Saturday closed, "
        f"{cal.closed_holiday_days:,} holiday closed, "
        f"{cal.unexplained_gap_days:,} unexplained gaps"
    )
    print(
        f"Aggregates: {result.aggregates.daily_rows:,} daily_sku_sales rows, "
        f"{result.aggregates.weekly_rows:,} weekly_sku_sales rows "
        f"({result.aggregates.open_weeks:,} open Mon-Sun weeks)"
    )
    print(
        f"Built {result.raw_load.db_path} and wrote {result.report_path} "
        f"in {result.elapsed_seconds:.2f}s"
    )
    return 0

"""Command-line interface for `make data` (`python -m reorderly.data`)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from reorderly.data.config import DEFAULT_DATASET_CONFIG
from reorderly.data.download import DataPipelineError
from reorderly.data.pipeline import build_raw_database


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m reorderly.data",
        description=(
            "Download, SHA-256 verify, and load raw UCI Online Retail II "
            "sheets into SQLite."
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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the raw data pipeline and return a shell exit code."""
    args = _build_parser().parse_args(argv)
    config = replace(
        DEFAULT_DATASET_CONFIG,
        raw_dir=args.raw_dir,
        db_path=args.db_path,
    )

    try:
        result = build_raw_database(config)
    except DataPipelineError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    action = (
        "Downloaded and verified"
        if result.download.downloaded
        else "Verified existing file (skipped download)"
    )
    size_mb = result.download.size_bytes / (1024 * 1024)
    print(f"{action}: {result.download.xlsx_path} ({size_mb:.2f} MiB)")
    print(f"SHA-256: {result.download.sha256}")
    for sheet in result.raw_load.sheets:
        print(f"  - {sheet.sheet_name}: {sheet.row_count:,} rows")
    print(
        f"Loaded {result.raw_load.total_rows:,} raw rows into "
        f"{result.raw_load.db_path} (table: raw_lines) "
        f"in {result.elapsed_seconds:.2f}s"
    )
    return 0

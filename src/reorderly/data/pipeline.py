"""End-to-end orchestration for raw data ingestion into SQLite."""

from __future__ import annotations

import time
from dataclasses import dataclass

from reorderly.data.config import DEFAULT_DATASET_CONFIG, DatasetConfig
from reorderly.data.download import DownloadResult, UrlOpener, ensure_raw_dataset
from reorderly.data.raw_loader import RawLoadResult, load_raw_to_sqlite


@dataclass(frozen=True)
class PipelineResult:
    """Combined outcome of raw download verification and SQLite loading."""

    download: DownloadResult
    raw_load: RawLoadResult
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

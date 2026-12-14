"""Data ingestion, verification, and raw storage for UCI Online Retail II."""

from reorderly.data.config import DEFAULT_DATASET_CONFIG, DatasetConfig
from reorderly.data.download import (
    ChecksumMismatchError,
    DataPipelineError,
    DownloadError,
    DownloadResult,
    compute_sha256,
    ensure_raw_dataset,
    verify_sha256,
)
from reorderly.data.pipeline import PipelineResult, build_raw_database
from reorderly.data.raw_loader import (
    RawLoadResult,
    SchemaError,
    SheetLoadStats,
    load_raw_to_sqlite,
)

__all__ = [
    "ChecksumMismatchError",
    "DEFAULT_DATASET_CONFIG",
    "DataPipelineError",
    "DatasetConfig",
    "DownloadError",
    "DownloadResult",
    "PipelineResult",
    "RawLoadResult",
    "SchemaError",
    "SheetLoadStats",
    "build_raw_database",
    "compute_sha256",
    "ensure_raw_dataset",
    "load_raw_to_sqlite",
    "verify_sha256",
]

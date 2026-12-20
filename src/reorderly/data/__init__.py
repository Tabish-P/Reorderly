"""Data ingestion, verification, cleaning, aggregation, and quality reporting."""

from reorderly.data.aggregate import (
    AggregateSummary,
    CalendarDayRecord,
    CalendarSummary,
    DayStatus,
    build_aggregates,
)
from reorderly.data.clean import (
    CleaningRuleAudit,
    CleaningSummary,
    IndependentQuirkCounts,
    clean_raw_lines,
)
from reorderly.data.config import (
    DEFAULT_CLEANING_CONFIG,
    DEFAULT_DATASET_CONFIG,
    CleaningConfig,
    DatasetConfig,
    ReturnsPolicy,
)
from reorderly.data.download import (
    ChecksumMismatchError,
    DataPipelineError,
    DownloadError,
    DownloadResult,
    compute_sha256,
    ensure_raw_dataset,
    verify_sha256,
)
from reorderly.data.mistaken_orders import (
    MistakenOrderMatch,
    MistakenOrderSummary,
    flag_mistaken_orders,
)
from reorderly.data.pipeline import (
    FullPipelineResult,
    PipelineResult,
    build_database,
    build_raw_database,
)
from reorderly.data.raw_loader import (
    RawLoadResult,
    SchemaError,
    SheetLoadStats,
    load_raw_to_sqlite,
    populate_raw_lines,
)
from reorderly.data.report import (
    render_data_quality_report,
    write_data_quality_report,
)

__all__ = [
    "AggregateSummary",
    "CalendarDayRecord",
    "CalendarSummary",
    "ChecksumMismatchError",
    "CleaningConfig",
    "CleaningRuleAudit",
    "CleaningSummary",
    "DEFAULT_CLEANING_CONFIG",
    "DEFAULT_DATASET_CONFIG",
    "DataPipelineError",
    "DatasetConfig",
    "DayStatus",
    "DownloadError",
    "DownloadResult",
    "FullPipelineResult",
    "IndependentQuirkCounts",
    "MistakenOrderMatch",
    "MistakenOrderSummary",
    "PipelineResult",
    "RawLoadResult",
    "ReturnsPolicy",
    "SchemaError",
    "SheetLoadStats",
    "build_aggregates",
    "build_database",
    "build_raw_database",
    "clean_raw_lines",
    "compute_sha256",
    "flag_mistaken_orders",
    "ensure_raw_dataset",
    "load_raw_to_sqlite",
    "populate_raw_lines",
    "render_data_quality_report",
    "verify_sha256",
    "write_data_quality_report",
]

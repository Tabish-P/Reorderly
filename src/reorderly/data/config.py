"""Pinned configuration for the UCI Online Retail II dataset.

All metadata values match docs/adr/ADR-001-dataset.md so there is a single
source of truth in code for download URL, integrity hash, expected workbook
schema, and local git-ignored storage paths.
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetConfig:
    """Immutable configuration for downloading and loading the raw dataset."""

    zip_url: str = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
    zip_filename: str = "online_retail_ii.zip"
    xlsx_filename: str = "online_retail_II.xlsx"
    expected_sha256: str = (
        "bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980"
    )
    sheet_names: tuple[str, ...] = ("Year 2009-2010", "Year 2010-2011")
    expected_columns: tuple[str, ...] = (
        "Invoice",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "Price",
        "Customer ID",
        "Country",
    )
    raw_dir: Path = Path("data/raw")
    db_path: Path = Path("data/reorderly.db")
    download_timeout_seconds: float = 60.0

    @property
    def zip_path(self) -> Path:
        """Local path where the downloaded zip archive is stored."""
        return self.raw_dir / self.zip_filename

    @property
    def xlsx_path(self) -> Path:
        """Local path where the extracted workbook is stored."""
        return self.raw_dir / self.xlsx_filename


DEFAULT_DATASET_CONFIG = DatasetConfig()

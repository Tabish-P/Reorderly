"""Pinned configuration for the UCI Online Retail II dataset and cleaning rules.

All metadata values and cleaning policies match docs/adr/ADR-001-dataset.md so
there is a single reviewed source of truth in code for download URL, integrity
hash, workbook schema, non-product stock codes, and UK holiday closures.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ReturnsPolicy = Literal["exclude", "net"]

# Reviewed non-product stock codes (normalized: upper-cased, trimmed).
# Audited against all 61 non-standard codes in UCI Online Retail II.
DEFAULT_NON_PRODUCT_CODES: tuple[str, ...] = (
    "ADJUST",
    "ADJUST2",
    "AMAZONFEE",
    "B",
    "BANK CHARGES",
    "C2",
    "CRUK",
    "D",
    "DOT",
    "GIFT",
    "M",
    "PADS",
    "POST",
    "S",
    "TEST001",
    "TEST002",
)

# Prefixes for non-product stock codes (e.g. GIFT_0001_10 .. GIFT_0001_90).
DEFAULT_NON_PRODUCT_PREFIXES: tuple[str, ...] = ("GIFT_",)

# Non-standard stock codes verified to be real merchandise (kept, not flagged
# as unrecognised).
DEFAULT_KNOWN_NONSTANDARD_PRODUCT_CODES: tuple[str, ...] = ("SP1002",)
DEFAULT_KNOWN_NONSTANDARD_PRODUCT_PREFIXES: tuple[str, ...] = ("DCGS",)

# UK holiday closures and Christmas/New Year shutdowns within 2009-12-01..2011-12-09.
DEFAULT_UK_CLOSED_HOLIDAYS: tuple[tuple[str, str], ...] = (
    # Christmas / New Year 2009-2010 shutdown
    ("2009-12-24", "Christmas / New Year shutdown"),
    ("2009-12-25", "Christmas Day"),
    ("2009-12-26", "Boxing Day"),
    ("2009-12-27", "Christmas / New Year shutdown"),
    ("2009-12-28", "Boxing Day (substitute)"),
    ("2009-12-29", "Christmas / New Year shutdown"),
    ("2009-12-30", "Christmas / New Year shutdown"),
    ("2009-12-31", "Christmas / New Year shutdown"),
    ("2010-01-01", "New Year's Day"),
    ("2010-01-02", "Christmas / New Year shutdown"),
    ("2010-01-03", "Christmas / New Year shutdown"),
    # UK Bank Holidays 2010
    ("2010-04-02", "Good Friday"),
    ("2010-04-04", "Easter Sunday"),
    ("2010-04-05", "Easter Monday"),
    ("2010-05-03", "Early May Bank Holiday"),
    ("2010-05-31", "Spring Bank Holiday"),
    ("2010-08-30", "Summer Bank Holiday"),
    # Christmas / New Year 2010-2011 shutdown
    ("2010-12-24", "Christmas / New Year shutdown"),
    ("2010-12-25", "Christmas Day"),
    ("2010-12-26", "Boxing Day"),
    ("2010-12-27", "Christmas Day (substitute)"),
    ("2010-12-28", "Boxing Day (substitute)"),
    ("2010-12-29", "Christmas / New Year shutdown"),
    ("2010-12-30", "Christmas / New Year shutdown"),
    ("2010-12-31", "Christmas / New Year shutdown"),
    ("2011-01-01", "New Year's Day"),
    ("2011-01-02", "Christmas / New Year shutdown"),
    ("2011-01-03", "New Year's Day (substitute)"),
    # UK Bank Holidays 2011
    ("2011-04-22", "Good Friday"),
    ("2011-04-24", "Easter Sunday"),
    ("2011-04-25", "Easter Monday"),
    ("2011-04-29", "Royal Wedding Bank Holiday"),
    ("2011-05-02", "Early May Bank Holiday"),
    ("2011-05-30", "Spring Bank Holiday"),
    ("2011-08-29", "Summer Bank Holiday"),
)


@dataclass(frozen=True)
class CleaningConfig:
    """Immutable, reviewed domain rules for cleaning raw retail transactions."""

    returns_policy: ReturnsPolicy = "exclude"
    non_product_codes: tuple[str, ...] = DEFAULT_NON_PRODUCT_CODES
    non_product_prefixes: tuple[str, ...] = DEFAULT_NON_PRODUCT_PREFIXES
    known_nonstandard_product_codes: tuple[str, ...] = (
        DEFAULT_KNOWN_NONSTANDARD_PRODUCT_CODES
    )
    known_nonstandard_product_prefixes: tuple[str, ...] = (
        DEFAULT_KNOWN_NONSTANDARD_PRODUCT_PREFIXES
    )
    known_closed_holidays: tuple[tuple[str, str], ...] = DEFAULT_UK_CLOSED_HOLIDAYS
    # Regular weekly closing day (Python date.weekday(): Monday=0 .. Saturday=5).
    closed_weekdays: tuple[int, ...] = (5,)

    # Mistaken order/cancel pairs (ADR-002 section d). Applied only when
    # returns_policy == "exclude". Under "net", cancellations already remain in
    # sales_lines, so flagging the sale as well would remove the same units twice.
    #
    # Window: the two known mistakes were reversed in 12 and 16 minutes. A
    # 60-minute window still covers a same-morning correction (SKU 22102, 48
    # minutes) and stays well below lagged returns such as SKU 84347 (28 days).
    mistaken_order_window_minutes: int = 60
    # Offset: issue #12 asks for a cancel that offsets most of the order. 80%
    # keeps near-complete reversals (for example 120 of 126) and leaves a
    # half-cancel in demand as an ordinary partial return. Both known cases
    # offset 100%.
    mistaken_order_min_offset_ratio: float = 0.80
    # Size: 1 means every order size. A 1-unit cancel minutes later is the same
    # kind of event as the 80,995-unit case; a large-only cutoff would leave
    # those small cancelled lines in demand.
    mistaken_order_min_quantity: int = 1

    def __post_init__(self) -> None:
        """Reject matching parameters that cannot define a usable pair rule."""
        if self.mistaken_order_window_minutes <= 0:
            raise ValueError("mistaken_order_window_minutes must be positive")
        if not 0.0 < self.mistaken_order_min_offset_ratio <= 1.0:
            raise ValueError(
                "mistaken_order_min_offset_ratio must be in the interval (0, 1]"
            )
        if self.mistaken_order_min_quantity < 1:
            raise ValueError("mistaken_order_min_quantity must be at least 1")

    def is_non_product_code(self, normalized_code: str) -> bool:
        """Return True if a normalized stock code is on the reviewed exclusion list."""
        if normalized_code in self.non_product_codes:
            return True
        return any(
            normalized_code.startswith(prefix) for prefix in self.non_product_prefixes
        )

    def is_known_nonstandard_product(self, normalized_code: str) -> bool:
        """Return True if a non-standard code is a verified real product."""
        if normalized_code in self.known_nonstandard_product_codes:
            return True
        return any(
            normalized_code.startswith(prefix)
            for prefix in self.known_nonstandard_product_prefixes
        )

    def holiday_map(self) -> dict[str, str]:
        """Return a mapping of ISO date ('YYYY-MM-DD') to holiday reason."""
        return dict(self.known_closed_holidays)


@dataclass(frozen=True)
class DatasetConfig:
    """Immutable configuration for downloading, loading, and cleaning the dataset."""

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
    report_path: Path = Path("data/data_quality_report.md")
    download_timeout_seconds: float = 60.0
    cleaning: CleaningConfig = CleaningConfig()

    @property
    def zip_path(self) -> Path:
        """Local path where the downloaded zip archive is stored."""
        return self.raw_dir / self.zip_filename

    @property
    def xlsx_path(self) -> Path:
        """Local path where the extracted workbook is stored."""
        return self.raw_dir / self.xlsx_filename


DEFAULT_CLEANING_CONFIG = CleaningConfig()
DEFAULT_DATASET_CONFIG = DatasetConfig()

"""Focused fixture-based unit tests for cleaning rules, calendar, and aggregates."""

from __future__ import annotations

import datetime as dt
import io
import sqlite3
import zipfile
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any, BinaryIO

import openpyxl

from reorderly.data import (
    DEFAULT_DATASET_CONFIG,
    CleaningConfig,
    DatasetConfig,
    DownloadResult,
    RawLoadResult,
    SheetLoadStats,
    build_aggregates,
    build_database,
    clean_raw_lines,
    compute_sha256,
    flag_mistaken_orders,
    render_data_quality_report,
)
from reorderly.data.raw_loader import CREATE_RAW_LINES_SQL, INSERT_RAW_LINE_SQL

RawTuple = tuple[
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

HEADERS = list(DEFAULT_DATASET_CONFIG.expected_columns)


def _row(
    *,
    sheet: str = "Year 2009-2010",
    row_num: int = 2,
    invoice: str | None = "500001",
    stock_code: str | None = "85048",
    description: str | None = "TEST PRODUCT",
    quantity: int | None = 5,
    invoice_date: str | None = "2010-06-07 10:00:00",
    price: float | None = 2.50,
    customer_id: str | None = "13085",
    country: str | None = "United Kingdom",
) -> RawTuple:
    """Build one raw_lines tuple with valid defaults so tests mutate only one field."""
    return (
        sheet,
        row_num,
        invoice,
        stock_code,
        description,
        quantity,
        invoice_date,
        price,
        customer_id,
        country,
    )


def _make_raw_conn(rows: list[RawTuple]) -> sqlite3.Connection:
    """Create an in-memory SQLite connection populated with `raw_lines`."""
    conn = sqlite3.connect(":memory:")
    conn.execute(CREATE_RAW_LINES_SQL)
    conn.executemany(INSERT_RAW_LINE_SQL, rows)
    return conn


def _rule_removed(summary_rules: tuple[Any, ...], rule_id: str) -> int:
    for rule in summary_rules:
        if rule.rule_id == rule_id:
            return int(rule.rows_removed)
    raise AssertionError(f"Rule {rule_id!r} not found")


def test_rule_sheet_overlap_dedupe_once_and_preserves_within_sheet_duplicates() -> None:
    overlap_date = "2010-12-01 09:00:00"
    rows = [
        # Sheet 1: one pre-overlap row + two identical overlap rows
        _row(
            sheet="Year 2009-2010",
            row_num=2,
            invoice="530001",
            invoice_date="2010-11-30 12:00:00",
        ),
        _row(
            sheet="Year 2009-2010",
            row_num=3,
            invoice="536365",
            invoice_date=overlap_date,
        ),
        _row(
            sheet="Year 2009-2010",
            row_num=4,
            invoice="536365",
            invoice_date=overlap_date,
        ),
        # Sheet 2: identical two overlap rows + one post-overlap row
        _row(
            sheet="Year 2010-2011",
            row_num=2,
            invoice="536365",
            invoice_date=overlap_date,
        ),
        _row(
            sheet="Year 2010-2011",
            row_num=3,
            invoice="536365",
            invoice_date=overlap_date,
        ),
        _row(
            sheet="Year 2010-2011",
            row_num=4,
            invoice="540001",
            invoice_date="2010-12-10 12:00:00",
        ),
    ]
    with _make_raw_conn(rows) as conn:
        summary = clean_raw_lines(conn)

    # Both overlap copies removed from Year 2009-2010; 1 within-sheet dup removed next.
    assert _rule_removed(summary.rules, "sheet_overlap_dedupe") == 2
    assert _rule_removed(summary.rules, "exact_duplicates") == 1
    assert summary.post_overlap_rows == 4
    assert summary.final_sales_rows == 3


def test_rule_excludes_a_adjustment_invoices() -> None:
    rows = [
        _row(row_num=2, invoice="500001"),
        # Violates ONLY the A-prefix rule (positive qty, positive price, valid code).
        _row(row_num=3, invoice="A563185"),
    ]
    with _make_raw_conn(rows) as conn:
        summary = clean_raw_lines(conn)
        kept = conn.execute("SELECT invoice FROM sales_lines").fetchall()

    assert _rule_removed(summary.rules, "a_adjustment_invoices") == 1
    assert summary.quirks.a_invoice_rows == 1
    assert kept == [("500001",)]


def test_rule_excludes_c_cancellations_and_reports_units_separately() -> None:
    rows = [
        _row(row_num=2, invoice="500001", quantity=10),
        _row(row_num=3, invoice="C500002", quantity=-4),
    ]
    with _make_raw_conn(rows) as conn:
        summary = clean_raw_lines(conn)
        kept = conn.execute("SELECT invoice, quantity FROM sales_lines").fetchall()

    assert summary.returns_policy == "exclude"
    assert _rule_removed(summary.rules, "c_cancellations") == 1
    assert summary.quirks.c_cancellation_rows == 1
    assert summary.quirks.c_cancellation_units == -4
    assert kept == [("500001", 10)]


def test_returns_policy_net_keeps_sale_and_matching_return() -> None:
    """Option b retains the return so summed demand is sale plus return."""
    config = DatasetConfig(cleaning=CleaningConfig(returns_policy="net"))
    rows = [
        _row(
            row_num=2,
            invoice="500001",
            stock_code="85048",
            quantity=10,
            invoice_date="2010-06-07 10:00:00",
            price=2.5,
        ),
        _row(
            row_num=3,
            invoice="C500001",
            stock_code="85048",
            quantity=-4,
            invoice_date="2010-06-07 11:30:00",
            price=2.5,
        ),
    ]
    with _make_raw_conn(rows) as conn:
        summary = clean_raw_lines(conn, config)
        kept = conn.execute(
            "SELECT invoice, stock_code, quantity FROM sales_lines ORDER BY source_row"
        ).fetchall()
        build_aggregates(conn, config)
        daily = conn.execute(
            "SELECT sale_date, quantity FROM daily_sku_sales"
        ).fetchall()

    assert summary.returns_policy == "net"
    assert _rule_removed(summary.rules, "c_cancellations") == 0
    assert summary.quirks.c_cancellation_rows == 1
    assert summary.quirks.c_cancellation_units == -4
    assert kept == [("500001", "85048", 10), ("C500001", "85048", -4)]
    assert summary.final_sales_units == 6
    assert daily == [("2010-06-07", 6)]


def test_rule_excludes_non_c_non_positive_quantities() -> None:
    rows = [
        _row(row_num=2, invoice="500001", quantity=8),
        _row(row_num=3, invoice="500002", quantity=-3),
        _row(row_num=4, invoice="500003", quantity=0),
    ]
    with _make_raw_conn(rows) as conn:
        summary = clean_raw_lines(conn)
        kept = conn.execute("SELECT invoice FROM sales_lines").fetchall()

    assert _rule_removed(summary.rules, "non_c_non_positive_quantity") == 2
    assert summary.quirks.non_c_non_positive_qty_rows == 2
    assert summary.quirks.non_c_non_positive_qty_units == -3
    assert kept == [("500001",)]


def test_rule_excludes_non_product_codes_and_surfaces_unrecognised_codes() -> None:
    rows = [
        _row(row_num=2, stock_code="85048", description="REAL ITEM"),
        _row(row_num=3, stock_code="POST", description="POSTAGE"),
        _row(row_num=4, stock_code="M", description="Manual"),
        _row(row_num=5, stock_code="BANK CHARGES", description="Bank Charges"),
        _row(row_num=6, stock_code="AMAZONFEE", description="AMAZON FEE"),
        _row(row_num=7, stock_code="GIFT_0001_20", description="Voucher"),
        # Real products with non-standard codes (must be kept, not flagged).
        _row(row_num=8, stock_code="DCGS0058", description="MISO PRETTY GUM"),
        _row(row_num=9, stock_code="SP1002", description="CHALKBOARD"),
        # Unrecognised non-standard code (must be kept AND listed for review).
        _row(row_num=10, stock_code="MYSTERY99", description="UNKNOWN ITEM"),
    ]
    with _make_raw_conn(rows) as conn:
        summary = clean_raw_lines(conn)
        kept_codes = [
            r[0]
            for r in conn.execute(
                "SELECT stock_code FROM sales_lines ORDER BY source_row"
            ).fetchall()
        ]

    assert _rule_removed(summary.rules, "non_product_stock_codes") == 5
    assert kept_codes == ["85048", "DCGS0058", "SP1002", "MYSTERY99"]
    assert summary.unrecognised_nonstandard_codes == (("MYSTERY99", 1, "UNKNOWN ITEM"),)


def test_rule_drops_non_positive_prices() -> None:
    rows = [
        _row(row_num=2, invoice="500001", price=3.25),
        _row(row_num=3, invoice="500002", price=0.0),
        _row(row_num=4, invoice="500003", price=-1.50),
    ]
    with _make_raw_conn(rows) as conn:
        summary = clean_raw_lines(conn)
        kept = conn.execute("SELECT invoice, price FROM sales_lines").fetchall()

    assert _rule_removed(summary.rules, "non_positive_price") == 2
    assert summary.quirks.non_positive_price_rows == 2
    assert summary.quirks.negative_price_rows == 1
    assert kept == [("500001", 3.25)]


def test_rule_drops_exact_duplicates_keeping_first_source_row() -> None:
    rows = [
        _row(row_num=2, invoice="500001", stock_code="85048", quantity=4),
        _row(row_num=3, invoice="500001", stock_code="85048", quantity=4),
        _row(row_num=4, invoice="500001", stock_code="85048", quantity=6),
    ]
    with _make_raw_conn(rows) as conn:
        summary = clean_raw_lines(conn)
        kept_rows = conn.execute(
            "SELECT source_row, quantity FROM sales_lines ORDER BY source_row"
        ).fetchall()

    assert _rule_removed(summary.rules, "exact_duplicates") == 1
    assert kept_rows == [(2, 4), (4, 6)]


def test_rule_keeps_missing_customer_id_and_description_and_counts_them() -> None:
    rows = [
        _row(row_num=2, invoice="500001", customer_id=None, description=None),
        _row(row_num=3, invoice="500002", customer_id="13085", description="MUG"),
    ]
    with _make_raw_conn(rows) as conn:
        summary = clean_raw_lines(conn)

    assert summary.final_sales_rows == 2
    assert sum(rule.rows_removed for rule in summary.rules) == 0
    assert summary.quirks.missing_customer_id_rows == 1
    assert summary.quirks.sales_missing_customer_id_rows == 1
    assert summary.quirks.missing_description_rows == 1
    assert summary.quirks.sales_missing_description_rows == 1


def test_stock_code_normalization_merges_casing_and_whitespace() -> None:
    rows = [
        _row(row_num=2, invoice="500001", stock_code="85123a"),
        _row(row_num=3, invoice="500002", stock_code=" 85123A "),
        _row(row_num=4, invoice="500003", stock_code="85123A"),
    ]
    with _make_raw_conn(rows) as conn:
        summary = clean_raw_lines(conn)
        stored = conn.execute(
            "SELECT stock_code, raw_stock_code FROM sales_lines ORDER BY source_row"
        ).fetchall()

    assert summary.normalized_code_rows == 2
    assert summary.distinct_skus == 1
    assert stored == [
        ("85123A", "85123a"),
        ("85123A", " 85123A "),
        ("85123A", "85123A"),
    ]


def test_calendar_distinguishes_open_saturday_holiday_and_unexplained_gap() -> None:
    # Span: Fri 2010-04-02 (holiday) .. Sat 2010-04-10 (closed Saturday)
    # Include sales on Thu 2010-04-01, Sat 2010-04-03 (open Saturday!),
    # Tue 2010-04-06, and Sun 2010-04-11; leave Wed 2010-04-07 as unexplained gap.
    cleaning = CleaningConfig(
        known_closed_holidays=(
            ("2010-04-02", "Good Friday"),
            ("2010-04-04", "Easter Sunday"),
            ("2010-04-05", "Easter Monday"),
        ),
        closed_weekdays=(5,),
    )
    config = DatasetConfig(cleaning=cleaning)
    rows = [
        _row(row_num=2, invoice="500001", invoice_date="2010-04-01 10:00:00"),
        _row(row_num=3, invoice="500002", invoice_date="2010-04-03 10:00:00"),
        _row(row_num=4, invoice="500003", invoice_date="2010-04-06 10:00:00"),
        _row(row_num=5, invoice="500004", invoice_date="2010-04-08 10:00:00"),
        _row(row_num=6, invoice="500005", invoice_date="2010-04-09 10:00:00"),
        _row(row_num=7, invoice="500006", invoice_date="2010-04-11 10:00:00"),
    ]
    with _make_raw_conn(rows) as conn:
        clean_raw_lines(conn, config)
        agg = build_aggregates(conn, config)
        statuses = dict(
            conn.execute("SELECT cal_date, day_status FROM calendar_days").fetchall()
        )

    assert statuses["2010-04-01"] == "open"
    assert statuses["2010-04-02"] == "closed_holiday"
    assert statuses["2010-04-03"] == "open"  # Open Saturday preserved!
    assert statuses["2010-04-04"] == "closed_holiday"
    assert statuses["2010-04-05"] == "closed_holiday"
    assert statuses["2010-04-07"] == "unexplained_gap"
    assert statuses["2010-04-10"] == "closed_saturday"

    assert agg.calendar.open_saturdays == ("2010-04-03",)
    assert agg.calendar.closed_holiday_days == 3
    assert agg.calendar.closed_saturday_days == 1
    assert agg.calendar.unexplained_gaps == ("2010-04-07",)


def test_daily_and_weekly_zero_fill_open_days_only_and_skip_closed_weeks() -> None:
    # Week 1 (2010-05-03..2010-05-09): Mon Bank Holiday; Tue 2010-05-04 open
    #   (SKU A = 10); Wed..Fri closed holiday; Sat closed; Sun 2010-05-09 open
    #   (SKU A = 5).
    # Week 2 (2010-05-10..2010-05-16): all 7 days closed -> skipped in weekly.
    # Week 3 (2010-05-17..2010-05-23): Mon open (SKU B = 7; SKU A = 0).
    holidays = (
        ("2010-05-03", "Early May Bank Holiday"),
        ("2010-05-05", "Shutdown"),
        ("2010-05-06", "Shutdown"),
        ("2010-05-07", "Shutdown"),
        ("2010-05-10", "Shutdown"),
        ("2010-05-11", "Shutdown"),
        ("2010-05-12", "Shutdown"),
        ("2010-05-13", "Shutdown"),
        ("2010-05-14", "Shutdown"),
        ("2010-05-16", "Shutdown"),
    )
    config = DatasetConfig(cleaning=CleaningConfig(known_closed_holidays=holidays))
    rows = [
        _row(
            row_num=2,
            invoice="500001",
            stock_code="10001",
            quantity=10,
            invoice_date="2010-05-04 09:00:00",
        ),
        _row(
            row_num=3,
            invoice="500002",
            stock_code="10001",
            quantity=5,
            invoice_date="2010-05-09 11:00:00",
        ),
        _row(
            row_num=4,
            invoice="500003",
            stock_code="10002",
            quantity=7,
            invoice_date="2010-05-17 14:00:00",
        ),
    ]
    with _make_raw_conn(rows) as conn:
        clean_raw_lines(conn, config)
        agg = build_aggregates(conn, config)
        daily_a = conn.execute(
            "SELECT sale_date, quantity FROM daily_sku_sales "
            "WHERE stock_code = '10001' ORDER BY sale_date"
        ).fetchall()
        daily_b = conn.execute(
            "SELECT sale_date, quantity FROM daily_sku_sales "
            "WHERE stock_code = '10002' ORDER BY sale_date"
        ).fetchall()
        weekly_a = conn.execute(
            "SELECT week_start, week_end, open_days, quantity FROM weekly_sku_sales "
            "WHERE stock_code = '10001' ORDER BY week_start"
        ).fetchall()
        weekly_b = conn.execute(
            "SELECT week_start, week_end, open_days, quantity FROM weekly_sku_sales "
            "WHERE stock_code = '10002' ORDER BY week_start"
        ).fetchall()

    # SKU A: only open days (2010-05-04, 2010-05-09, and zero-filled 2010-05-17).
    # Zero rows on closed holidays or Saturdays!
    assert daily_a == [
        ("2010-05-04", 10),
        ("2010-05-09", 5),
        ("2010-05-17", 0),
    ]
    # SKU B launched 2010-05-17: NO pre-launch fake zeros in Week 1!
    assert daily_b == [("2010-05-17", 7)]

    # Weekly Mon-Sun: Week 2 (fully closed) skipped; Week 3 zero-filled for SKU A.
    assert agg.open_weeks == 2
    assert agg.fully_closed_weeks == 1
    assert weekly_a == [
        ("2010-05-03", "2010-05-09", 2, 15),
        ("2010-05-17", "2010-05-23", 1, 0),
    ]
    assert weekly_b == [
        ("2010-05-17", "2010-05-23", 1, 7),
    ]
    assert agg.total_units == 22


def _build_tiny_zip_fixture(tmp_path: Path) -> tuple[DatasetConfig, bytes]:
    """Create a tiny 2-sheet zipped workbook fixture for end-to-end build_database."""
    wb = openpyxl.Workbook()
    active = wb.active
    assert active is not None
    wb.remove(active)

    overlap_row = [
        536365,
        "85123a",
        "WHITE HANGING HEART",
        6,
        dt.datetime(2010, 12, 1, 8, 26, 0),
        2.55,
        None,
        "United Kingdom",
    ]
    sheets: dict[str, list[list[Any]]] = {
        "Year 2009-2010": [
            HEADERS,
            [
                489434,
                85048,
                "GLASS BALL",
                12,
                dt.datetime(2010, 11, 29, 9, 0, 0),
                6.95,
                13085.0,
                "United Kingdom",
            ],
            [
                "C489449",
                85048,
                "GLASS BALL",
                -2,
                dt.datetime(2010, 11, 29, 10, 0, 0),
                6.95,
                13085.0,
                "United Kingdom",
            ],
            overlap_row,
        ],
        "Year 2010-2011": [
            HEADERS,
            overlap_row,
            [
                536366,
                "POST",
                "POSTAGE",
                1,
                dt.datetime(2010, 12, 2, 11, 0, 0),
                18.0,
                13085.0,
                "United Kingdom",
            ],
            [
                536367,
                "85123A",
                "WHITE HANGING HEART",
                4,
                dt.datetime(2010, 12, 3, 12, 0, 0),
                2.55,
                13085.0,
                "United Kingdom",
            ],
        ],
    }
    for name, sheet_rows in sheets.items():
        ws = wb.create_sheet(title=name)
        for r in sheet_rows:
            ws.append(r)

    src_xlsx = tmp_path / "fixture.xlsx"
    wb.save(src_xlsx)
    wb.close()

    expected_sha = compute_sha256(src_xlsx)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(DEFAULT_DATASET_CONFIG.xlsx_filename, src_xlsx.read_bytes())

    config = DatasetConfig(
        raw_dir=tmp_path / "raw",
        db_path=tmp_path / "reorderly.db",
        report_path=tmp_path / "data_quality_report.md",
        expected_sha256=expected_sha,
    )
    return config, buf.getvalue()


def test_build_database_is_idempotent_and_writes_complete_report(
    tmp_path: Path,
) -> None:
    config, zip_payload = _build_tiny_zip_fixture(tmp_path)

    def _ok_opener(url: str, timeout: float) -> AbstractContextManager[BinaryIO]:
        del url, timeout
        return nullcontext(io.BytesIO(zip_payload))

    def _no_network_opener(
        url: str, timeout: float
    ) -> AbstractContextManager[BinaryIO]:
        del url, timeout
        raise AssertionError("Rerun must skip network download")

    first = build_database(config, opener=_ok_opener)
    assert first.download.downloaded is True
    assert first.cleaning.raw_rows == 6
    assert first.cleaning.final_sales_rows == 3
    assert first.cleaning.final_sales_units == 22
    assert first.report_path.exists()

    report_text = first.report_path.read_text(encoding="utf-8")
    assert "## 3. Sequential Cleaning Waterfall" in report_text
    assert "`sheet_overlap_dedupe`" in report_text
    assert "`c_cancellations`" in report_text
    assert "Missing `Customer ID`" in report_text
    assert "## 6. Calendar & No-Transaction Days" in report_text
    assert "Blank rows skipped" in report_text
    assert "observed no-sales days" in report_text

    with sqlite3.connect(config.db_path) as conn:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        assert tables == {
            "raw_lines",
            "sales_lines",
            "calendar_days",
            "daily_sku_sales",
            "weekly_sku_sales",
        }
        first_weekly = conn.execute(
            "SELECT * FROM weekly_sku_sales ORDER BY stock_code, week_start"
        ).fetchall()

    second = build_database(config, opener=_no_network_opener)
    assert second.download.downloaded is False
    with sqlite3.connect(config.db_path) as conn:
        second_weekly = conn.execute(
            "SELECT * FROM weekly_sku_sales ORDER BY stock_code, week_start"
        ).fetchall()

    assert second_weekly == first_weekly
    assert second.report_path.read_text(encoding="utf-8") == report_text


def test_report_says_missing_descriptions_were_removed_by_other_rules() -> None:
    """A missing description that fails another rule must not be labelled Kept."""
    rows = [
        _row(row_num=2, invoice="500001", description="MUG", quantity=3),
        _row(row_num=3, invoice="500002", description=None, price=0.0, quantity=1),
    ]
    config = DatasetConfig(cleaning=CleaningConfig(known_closed_holidays=()))
    with _make_raw_conn(rows) as conn:
        cleaning = clean_raw_lines(conn, config)
        mistaken_orders = flag_mistaken_orders(conn, config)
        aggregates = build_aggregates(conn, config)

    assert cleaning.quirks.missing_description_rows == 1
    assert cleaning.quirks.sales_missing_description_rows == 0

    report = render_data_quality_report(
        download=DownloadResult(
            xlsx_path=Path("fixture.xlsx"),
            sha256="ab" * 32,
            downloaded=False,
            size_bytes=128,
        ),
        raw_load=RawLoadResult(
            db_path=Path("fixture.db"),
            sheets=(
                SheetLoadStats(
                    sheet_name="Year 2009-2010",
                    row_count=2,
                    blank_rows_skipped=1,
                ),
            ),
        ),
        cleaning=cleaning,
        mistaken_orders=mistaken_orders,
        aggregates=aggregates,
        config=config,
    )
    description_lines = [
        line for line in report.splitlines() if "Missing `Description`" in line
    ]
    assert description_lines == [
        "| Missing `Description` | 1 (none remain in `sales_lines`) "
        "| 50.00% | Removed by other rules — missing description is not a drop "
        "rule; these rows were excluded by cancellations, non-product codes, "
        "prices, duplicates, or another rule |"
    ]
    assert "**Kept**" not in description_lines[0]
    assert "| `Year 2009-2010` | 2 | 1 |" in report
    assert "observed no-sales days" in report
    customer_lines = [
        line for line in report.splitlines() if "Missing `Customer ID`" in line
    ]
    assert len(customer_lines) == 1
    assert "**Kept**" in customer_lines[0]

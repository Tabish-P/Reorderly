"""Fixture tests for mistaken order/cancel matching and demand exclusion."""

from __future__ import annotations

import sqlite3

from reorderly.data import (
    CleaningConfig,
    DatasetConfig,
    build_aggregates,
    clean_raw_lines,
    flag_mistaken_orders,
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
    conn = sqlite3.connect(":memory:")
    conn.execute(CREATE_RAW_LINES_SQL)
    conn.executemany(INSERT_RAW_LINE_SQL, rows)
    return conn


def _run_match(
    rows: list[RawTuple],
    config: DatasetConfig | None = None,
) -> tuple[sqlite3.Connection, object]:
    conn = _make_raw_conn(rows)
    active = config or DatasetConfig()
    clean_raw_lines(conn, active)
    summary = flag_mistaken_orders(conn, active)
    build_aggregates(conn, active)
    return conn, summary


def test_matched_pair_is_flagged_and_excluded_from_aggregates() -> None:
    rows = [
        _row(
            row_num=2,
            invoice="500001",
            quantity=20,
            invoice_date="2010-06-07 10:00:00",
        ),
        _row(
            row_num=3,
            invoice="C500002",
            quantity=-20,
            invoice_date="2010-06-07 10:12:00",
        ),
        _row(
            row_num=4,
            invoice="500003",
            quantity=4,
            invoice_date="2010-06-07 11:00:00",
        ),
    ]
    conn, summary = _run_match(rows)
    flagged = conn.execute(
        """
        SELECT invoice, mistaken_order, matched_cancel_invoice
        FROM sales_lines
        ORDER BY source_row
        """
    ).fetchall()
    daily = conn.execute(
        "SELECT quantity FROM daily_sku_sales WHERE stock_code = '85048'"
    ).fetchall()
    weekly = conn.execute(
        "SELECT quantity FROM weekly_sku_sales WHERE stock_code = '85048'"
    ).fetchall()
    raw_count = conn.execute("SELECT COUNT(*) FROM raw_lines").fetchone()
    conn.close()

    assert summary.pair_count == 1
    assert summary.units_excluded == 20
    assert flagged == [("500001", 1, "C500002"), ("500003", 0, None)]
    assert daily == [(4,)]
    assert weekly == [(4,)]
    assert raw_count == (3,)


def test_partial_cancellation_at_or_above_offset_excludes_whole_order() -> None:
    rows = [
        _row(
            row_num=2,
            invoice="500001",
            quantity=100,
            invoice_date="2010-06-07 10:00:00",
        ),
        _row(
            row_num=3,
            invoice="C500002",
            quantity=-85,
            invoice_date="2010-06-07 10:10:00",
        ),
        _row(
            row_num=4,
            invoice="500010",
            stock_code="85049",
            quantity=100,
            invoice_date="2010-06-07 10:00:00",
        ),
        _row(
            row_num=5,
            invoice="C500011",
            stock_code="85049",
            quantity=-50,
            invoice_date="2010-06-07 10:10:00",
        ),
    ]
    conn, summary = _run_match(rows)
    flags = dict(
        conn.execute(
            "SELECT stock_code, mistaken_order FROM sales_lines ORDER BY stock_code"
        ).fetchall()
    )
    daily = dict(
        conn.execute(
            "SELECT stock_code, quantity FROM daily_sku_sales WHERE line_count > 0"
        ).fetchall()
    )
    conn.close()

    assert summary.pair_count == 1
    assert summary.units_excluded == 100
    assert flags == {"85048": 1, "85049": 0}
    assert daily == {"85049": 100}


def test_unrelated_cancellation_does_not_flag_the_sale() -> None:
    rows = [
        _row(
            row_num=2,
            invoice="500001",
            quantity=20,
            customer_id="13085",
            invoice_date="2010-06-07 10:00:00",
        ),
        _row(
            row_num=3,
            invoice="C500002",
            quantity=-20,
            customer_id="14000",
            invoice_date="2010-06-07 10:12:00",
        ),
    ]
    conn, summary = _run_match(rows)
    flag = conn.execute("SELECT mistaken_order FROM sales_lines").fetchone()
    daily = conn.execute("SELECT quantity FROM daily_sku_sales").fetchone()
    conn.close()

    assert summary.pair_count == 0
    assert flag == (0,)
    assert daily == (20,)


def test_cancellation_before_the_order_is_not_matched() -> None:
    rows = [
        _row(
            row_num=2,
            invoice="C500001",
            quantity=-12,
            invoice_date="2010-06-07 10:00:00",
        ),
        _row(
            row_num=3,
            invoice="500002",
            quantity=12,
            invoice_date="2010-06-07 10:05:00",
        ),
    ]
    conn, summary = _run_match(rows)
    flag = conn.execute("SELECT invoice, mistaken_order FROM sales_lines").fetchone()
    conn.close()

    assert summary.pair_count == 0
    assert flag == ("500002", 0)


def test_one_cancellation_matches_only_the_nearest_earlier_order() -> None:
    rows = [
        _row(
            row_num=2,
            invoice="500001",
            quantity=15,
            invoice_date="2010-06-07 10:00:00",
        ),
        _row(
            row_num=3,
            invoice="500002",
            quantity=15,
            invoice_date="2010-06-07 10:20:00",
        ),
        _row(
            row_num=4,
            invoice="C500003",
            quantity=-15,
            invoice_date="2010-06-07 10:25:00",
        ),
    ]
    conn, summary = _run_match(rows)
    flags = conn.execute(
        """
        SELECT invoice, mistaken_order, matched_cancel_invoice
        FROM sales_lines
        ORDER BY source_row
        """
    ).fetchall()
    daily = conn.execute("SELECT quantity FROM daily_sku_sales").fetchone()
    conn.close()

    assert summary.pair_count == 1
    assert flags == [
        ("500001", 0, None),
        ("500002", 1, "C500003"),
    ]
    assert daily == (15,)


def test_cancellation_outside_the_time_window_is_not_matched() -> None:
    rows = [
        _row(
            row_num=2,
            invoice="500001",
            quantity=18,
            invoice_date="2010-06-07 10:00:00",
        ),
        _row(
            row_num=3,
            invoice="C500002",
            quantity=-18,
            invoice_date="2010-06-07 11:01:00",
        ),
    ]
    conn, summary = _run_match(rows)
    flag = conn.execute("SELECT mistaken_order FROM sales_lines").fetchone()
    conn.close()

    assert summary.pair_count == 0
    assert flag == (0,)


def test_missing_customer_id_does_not_match() -> None:
    rows = [
        _row(
            row_num=2,
            invoice="500001",
            quantity=9,
            customer_id=None,
            invoice_date="2010-06-07 10:00:00",
        ),
        _row(
            row_num=3,
            invoice="C500002",
            quantity=-9,
            customer_id=None,
            invoice_date="2010-06-07 10:08:00",
        ),
    ]
    conn, summary = _run_match(rows)
    flag = conn.execute("SELECT mistaken_order FROM sales_lines").fetchone()
    conn.close()

    assert summary.pair_count == 0
    assert flag == (0,)


def test_duplicated_cancellation_line_is_counted_once() -> None:
    rows = [
        _row(
            row_num=2,
            invoice="500001",
            quantity=11,
            invoice_date="2010-06-07 10:00:00",
        ),
        _row(
            row_num=3,
            invoice="500002",
            quantity=11,
            invoice_date="2010-06-07 10:05:00",
        ),
        _row(
            sheet="Year 2009-2010",
            row_num=4,
            invoice="C500003",
            quantity=-11,
            invoice_date="2010-06-07 10:10:00",
        ),
        _row(
            sheet="Year 2010-2011",
            row_num=2,
            invoice="C500003",
            quantity=-11,
            invoice_date="2010-06-07 10:10:00",
        ),
    ]
    conn, summary = _run_match(rows)
    flags = conn.execute(
        "SELECT invoice, mistaken_order FROM sales_lines ORDER BY invoice"
    ).fetchall()
    conn.close()

    assert summary.pair_count == 1
    assert flags == [("500001", 0), ("500002", 1)]


def test_matching_is_identical_on_a_second_run() -> None:
    rows = [
        _row(
            row_num=2,
            invoice="500001",
            quantity=20,
            invoice_date="2010-06-07 10:00:00",
        ),
        _row(
            row_num=3,
            invoice="C500002",
            quantity=-20,
            invoice_date="2010-06-07 10:12:00",
        ),
        _row(
            row_num=4,
            invoice="500003",
            quantity=4,
            invoice_date="2010-06-07 11:00:00",
        ),
    ]
    first_conn, first = _run_match(rows)
    first_flags = first_conn.execute(
        """
        SELECT source_row, mistaken_order, matched_cancel_invoice
        FROM sales_lines
        ORDER BY source_row
        """
    ).fetchall()
    first_daily = first_conn.execute(
        "SELECT sale_date, quantity FROM daily_sku_sales ORDER BY sale_date"
    ).fetchall()
    first_conn.close()

    second_conn, second = _run_match(rows)
    second_flags = second_conn.execute(
        """
        SELECT source_row, mistaken_order, matched_cancel_invoice
        FROM sales_lines
        ORDER BY source_row
        """
    ).fetchall()
    second_daily = second_conn.execute(
        "SELECT sale_date, quantity FROM daily_sku_sales ORDER BY sale_date"
    ).fetchall()
    second_conn.close()

    assert first.matches == second.matches
    assert first_flags == second_flags
    assert first_daily == second_daily


def test_sku_with_only_a_flagged_line_drops_out_of_aggregates() -> None:
    rows = [
        _row(
            row_num=2,
            invoice="500001",
            stock_code="23843",
            quantity=80,
            invoice_date="2010-06-07 10:00:00",
        ),
        _row(
            row_num=3,
            invoice="C500002",
            stock_code="23843",
            quantity=-80,
            invoice_date="2010-06-07 10:12:00",
        ),
        _row(
            row_num=4,
            invoice="500003",
            stock_code="85048",
            quantity=3,
            invoice_date="2010-06-07 11:00:00",
        ),
    ]
    conn, summary = _run_match(rows)
    daily_skus = [
        row[0]
        for row in conn.execute(
            "SELECT DISTINCT stock_code FROM daily_sku_sales ORDER BY stock_code"
        ).fetchall()
    ]
    weekly_skus = [
        row[0]
        for row in conn.execute(
            "SELECT DISTINCT stock_code FROM weekly_sku_sales ORDER BY stock_code"
        ).fetchall()
    ]
    kept_flagged = conn.execute(
        "SELECT COUNT(*) FROM sales_lines WHERE stock_code = '23843'"
    ).fetchone()
    conn.close()

    assert summary.pair_count == 1
    assert daily_skus == ["85048"]
    assert weekly_skus == ["85048"]
    assert kept_flagged == (1,)


def test_net_returns_policy_does_not_flag_mistaken_orders() -> None:
    config = DatasetConfig(cleaning=CleaningConfig(returns_policy="net"))
    rows = [
        _row(
            row_num=2,
            invoice="500001",
            quantity=20,
            invoice_date="2010-06-07 10:00:00",
        ),
        _row(
            row_num=3,
            invoice="C500002",
            quantity=-20,
            invoice_date="2010-06-07 10:12:00",
        ),
    ]
    conn, summary = _run_match(rows, config)
    flags = conn.execute(
        "SELECT invoice, quantity, mistaken_order FROM sales_lines ORDER BY source_row"
    ).fetchall()
    daily = conn.execute("SELECT quantity FROM daily_sku_sales").fetchone()
    conn.close()

    assert summary.applied is False
    assert summary.pair_count == 0
    assert flags == [("500001", 20, 0), ("C500002", -20, 0)]
    assert daily == (0,)

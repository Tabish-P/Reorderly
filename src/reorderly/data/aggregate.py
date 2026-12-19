"""Calendar labeling and daily/weekly per-SKU aggregation tables in SQLite."""

from __future__ import annotations

import datetime as dt
import sqlite3
from dataclasses import dataclass
from typing import Literal

from reorderly.data.config import DEFAULT_DATASET_CONFIG, DatasetConfig

DayStatus = Literal["open", "closed_saturday", "closed_holiday", "unexplained_gap"]

CREATE_CALENDAR_DAYS_SQL = """
CREATE TABLE calendar_days (
    cal_date TEXT PRIMARY KEY,
    weekday INTEGER NOT NULL,
    day_status TEXT NOT NULL,
    closure_reason TEXT,
    is_open INTEGER NOT NULL,
    week_start TEXT NOT NULL,
    week_end TEXT NOT NULL
)
"""

CREATE_DAILY_SKU_SALES_SQL = """
CREATE TABLE daily_sku_sales (
    stock_code TEXT NOT NULL,
    sale_date TEXT NOT NULL,
    week_start TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    revenue REAL NOT NULL,
    line_count INTEGER NOT NULL,
    invoice_count INTEGER NOT NULL,
    PRIMARY KEY (stock_code, sale_date)
)
"""

CREATE_WEEKLY_SKU_SALES_SQL = """
CREATE TABLE weekly_sku_sales (
    stock_code TEXT NOT NULL,
    week_start TEXT NOT NULL,
    week_end TEXT NOT NULL,
    open_days INTEGER NOT NULL,
    quantity INTEGER NOT NULL,
    revenue REAL NOT NULL,
    line_count INTEGER NOT NULL,
    invoice_count INTEGER NOT NULL,
    PRIMARY KEY (stock_code, week_start)
)
"""

CREATE_AGGREGATE_INDEXES_SQL: tuple[str, ...] = (
    "CREATE INDEX idx_calendar_days_week_start ON calendar_days (week_start)",
    "CREATE INDEX idx_daily_sku_sales_date ON daily_sku_sales (sale_date)",
    "CREATE INDEX idx_weekly_sku_sales_week ON weekly_sku_sales (week_start)",
)

# Demand series skip mistaken orders that were flagged after cleaning.
DEMAND_SALES_PREDICATE = "mistaken_order = 0"

POPULATE_DAILY_SQL = """
WITH sku_span AS (
    SELECT stock_code, MIN(sale_date) AS first_sale_date
    FROM sales_lines
    WHERE mistaken_order = 0
    GROUP BY stock_code
),
daily_actuals AS (
    SELECT
        stock_code,
        sale_date,
        SUM(quantity) AS quantity,
        ROUND(SUM(revenue), 4) AS revenue,
        COUNT(*) AS line_count,
        COUNT(DISTINCT invoice) AS invoice_count
    FROM sales_lines
    WHERE mistaken_order = 0
    GROUP BY stock_code, sale_date
)
INSERT INTO daily_sku_sales (
    stock_code,
    sale_date,
    week_start,
    quantity,
    revenue,
    line_count,
    invoice_count
)
SELECT
    s.stock_code,
    c.cal_date,
    c.week_start,
    COALESCE(a.quantity, 0),
    COALESCE(a.revenue, 0.0),
    COALESCE(a.line_count, 0),
    COALESCE(a.invoice_count, 0)
FROM sku_span s
JOIN calendar_days c
    ON c.is_open = 1
   AND c.cal_date >= s.first_sale_date
LEFT JOIN daily_actuals a
    ON a.stock_code = s.stock_code
   AND a.sale_date = c.cal_date
ORDER BY s.stock_code, c.cal_date
"""

POPULATE_WEEKLY_SQL = """
WITH week_calendar AS (
    SELECT
        week_start,
        week_end,
        SUM(is_open) AS open_days
    FROM calendar_days
    GROUP BY week_start, week_end
    HAVING SUM(is_open) > 0
),
sku_first_week AS (
    SELECT
        sl.stock_code,
        MIN(c.week_start) AS first_week_start
    FROM sales_lines sl
    JOIN calendar_days c ON c.cal_date = sl.sale_date
    WHERE sl.mistaken_order = 0
    GROUP BY sl.stock_code
),
weekly_actuals AS (
    SELECT
        sl.stock_code,
        c.week_start,
        SUM(sl.quantity) AS quantity,
        ROUND(SUM(sl.revenue), 4) AS revenue,
        COUNT(*) AS line_count,
        COUNT(DISTINCT sl.invoice) AS invoice_count
    FROM sales_lines sl
    JOIN calendar_days c ON c.cal_date = sl.sale_date
    WHERE sl.mistaken_order = 0
    GROUP BY sl.stock_code, c.week_start
)
INSERT INTO weekly_sku_sales (
    stock_code,
    week_start,
    week_end,
    open_days,
    quantity,
    revenue,
    line_count,
    invoice_count
)
SELECT
    s.stock_code,
    w.week_start,
    w.week_end,
    w.open_days,
    COALESCE(a.quantity, 0),
    COALESCE(a.revenue, 0.0),
    COALESCE(a.line_count, 0),
    COALESCE(a.invoice_count, 0)
FROM sku_first_week s
JOIN week_calendar w
    ON w.week_start >= s.first_week_start
LEFT JOIN weekly_actuals a
    ON a.stock_code = s.stock_code
   AND a.week_start = w.week_start
ORDER BY s.stock_code, w.week_start
"""


@dataclass(frozen=True)
class CalendarDayRecord:
    """One day on the full retail calendar with its open/closed classification."""

    cal_date: str
    weekday: int
    day_status: DayStatus
    closure_reason: str | None
    is_open: bool
    week_start: str
    week_end: str


@dataclass(frozen=True)
class CalendarSummary:
    """Summary of open, closed, and unexplained no-sales days across the dataset."""

    start_date: str | None
    end_date: str | None
    total_calendar_days: int
    open_days: int
    closed_saturday_days: int
    closed_holiday_days: int
    unexplained_gap_days: int
    open_saturdays: tuple[str, ...]
    closed_holidays: tuple[tuple[str, str], ...]
    unexplained_gaps: tuple[str, ...]

    @property
    def no_sales_days(self) -> int:
        """Total calendar days without sales transactions."""
        return (
            self.closed_saturday_days
            + self.closed_holiday_days
            + self.unexplained_gap_days
        )


@dataclass(frozen=True)
class AggregateSummary:
    """Counts and calendar breakdown produced by daily and weekly aggregation."""

    calendar: CalendarSummary
    distinct_skus: int
    daily_rows: int
    daily_zero_filled_rows: int
    weekly_rows: int
    weekly_zero_filled_rows: int
    open_weeks: int
    fully_closed_weeks: int
    total_units: int


def _monday_sunday_bounds(day: dt.date) -> tuple[str, str]:
    """Return ISO `(week_start_monday, week_end_sunday)` for `day`."""
    monday = day - dt.timedelta(days=day.weekday())
    sunday = monday + dt.timedelta(days=6)
    return monday.isoformat(), sunday.isoformat()


def _classify_day(
    day: dt.date,
    *,
    active_dates: set[str],
    holiday_map: dict[str, str],
    closed_weekdays: tuple[int, ...],
) -> CalendarDayRecord:
    """Classify a single calendar day as open, closed_saturday, holiday, or gap."""
    iso = day.isoformat()
    week_start, week_end = _monday_sunday_bounds(day)

    if iso in active_dates:
        return CalendarDayRecord(
            cal_date=iso,
            weekday=day.weekday(),
            day_status="open",
            closure_reason=None,
            is_open=True,
            week_start=week_start,
            week_end=week_end,
        )

    holiday_reason = holiday_map.get(iso)
    if day.weekday() in closed_weekdays:
        reason = (
            f"Regular Saturday closure ({holiday_reason})"
            if holiday_reason is not None
            else "Regular Saturday closure"
        )
        return CalendarDayRecord(
            cal_date=iso,
            weekday=day.weekday(),
            day_status="closed_saturday",
            closure_reason=reason,
            is_open=False,
            week_start=week_start,
            week_end=week_end,
        )

    if holiday_reason is not None:
        return CalendarDayRecord(
            cal_date=iso,
            weekday=day.weekday(),
            day_status="closed_holiday",
            closure_reason=holiday_reason,
            is_open=False,
            week_start=week_start,
            week_end=week_end,
        )

    return CalendarDayRecord(
        cal_date=iso,
        weekday=day.weekday(),
        day_status="unexplained_gap",
        closure_reason="No transactions (unexplained gap)",
        is_open=False,
        week_start=week_start,
        week_end=week_end,
    )


def build_aggregates(
    conn: sqlite3.Connection,
    config: DatasetConfig = DEFAULT_DATASET_CONFIG,
) -> AggregateSummary:
    """Build `calendar_days`, `daily_sku_sales`, and `weekly_sku_sales` in `conn`."""
    conn.execute("DROP TABLE IF EXISTS weekly_sku_sales")
    conn.execute("DROP TABLE IF EXISTS daily_sku_sales")
    conn.execute("DROP TABLE IF EXISTS calendar_days")

    conn.execute(CREATE_CALENDAR_DAYS_SQL)
    conn.execute(CREATE_DAILY_SKU_SALES_SQL)
    conn.execute(CREATE_WEEKLY_SKU_SALES_SQL)

    span_row = conn.execute(
        """
        SELECT MIN(sale_date), MAX(sale_date)
        FROM sales_lines
        WHERE mistaken_order = 0
        """
    ).fetchone()
    if span_row is None or span_row[0] is None or span_row[1] is None:
        for index_sql in CREATE_AGGREGATE_INDEXES_SQL:
            conn.execute(index_sql)
        empty_cal = CalendarSummary(
            start_date=None,
            end_date=None,
            total_calendar_days=0,
            open_days=0,
            closed_saturday_days=0,
            closed_holiday_days=0,
            unexplained_gap_days=0,
            open_saturdays=(),
            closed_holidays=(),
            unexplained_gaps=(),
        )
        return AggregateSummary(
            calendar=empty_cal,
            distinct_skus=0,
            daily_rows=0,
            daily_zero_filled_rows=0,
            weekly_rows=0,
            weekly_zero_filled_rows=0,
            open_weeks=0,
            fully_closed_weeks=0,
            total_units=0,
        )

    start_date = dt.date.fromisoformat(str(span_row[0]))
    end_date = dt.date.fromisoformat(str(span_row[1]))

    active_dates = {
        str(row[0])
        for row in conn.execute(
            """
            SELECT DISTINCT sale_date
            FROM sales_lines
            WHERE mistaken_order = 0
            """
        ).fetchall()
    }
    holiday_map = config.cleaning.holiday_map()
    closed_weekdays = config.cleaning.closed_weekdays

    records: list[CalendarDayRecord] = []
    current = start_date
    while current <= end_date:
        records.append(
            _classify_day(
                current,
                active_dates=active_dates,
                holiday_map=holiday_map,
                closed_weekdays=closed_weekdays,
            )
        )
        current += dt.timedelta(days=1)

    conn.executemany(
        """
        INSERT INTO calendar_days (
            cal_date, weekday, day_status, closure_reason,
            is_open, week_start, week_end
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                rec.cal_date,
                rec.weekday,
                rec.day_status,
                rec.closure_reason,
                1 if rec.is_open else 0,
                rec.week_start,
                rec.week_end,
            )
            for rec in records
        ],
    )

    conn.execute(POPULATE_DAILY_SQL)
    conn.execute(POPULATE_WEEKLY_SQL)

    for index_sql in CREATE_AGGREGATE_INDEXES_SQL:
        conn.execute(index_sql)

    # Verify volume-conservation and closed-day invariants.
    # Flagged mistaken orders stay in sales_lines for audit and are omitted
    # from demand, so daily and weekly units must equal unflagged sales units.
    sales_units = int(
        conn.execute("SELECT COALESCE(SUM(quantity), 0) FROM sales_lines").fetchone()[0]
    )
    flagged_units = int(
        conn.execute(
            """
            SELECT COALESCE(SUM(quantity), 0)
            FROM sales_lines
            WHERE mistaken_order = 1
            """
        ).fetchone()[0]
    )
    demand_units = sales_units - flagged_units
    daily_units = int(
        conn.execute(
            "SELECT COALESCE(SUM(quantity), 0) FROM daily_sku_sales"
        ).fetchone()[0]
    )
    weekly_units = int(
        conn.execute(
            "SELECT COALESCE(SUM(quantity), 0) FROM weekly_sku_sales"
        ).fetchone()[0]
    )
    closed_day_leaks = int(
        conn.execute(
            """
            SELECT COUNT(*)
            FROM daily_sku_sales d
            JOIN calendar_days c ON c.cal_date = d.sale_date
            WHERE c.is_open = 0
            """
        ).fetchone()[0]
    )
    if daily_units != demand_units or weekly_units != demand_units:
        raise RuntimeError(
            "Aggregate unit conservation failed: "
            f"sales={sales_units}, flagged={flagged_units}, "
            f"demand={demand_units}, daily={daily_units}, weekly={weekly_units}"
        )
    if closed_day_leaks != 0:
        raise RuntimeError(
            f"Found {closed_day_leaks} daily_sku_sales rows on closed/gap days"
        )

    distinct_skus = int(
        conn.execute(
            """
            SELECT COUNT(DISTINCT stock_code)
            FROM sales_lines
            WHERE mistaken_order = 0
            """
        ).fetchone()[0]
    )
    daily_rows = int(conn.execute("SELECT COUNT(*) FROM daily_sku_sales").fetchone()[0])
    daily_zero_filled = int(
        conn.execute(
            "SELECT COUNT(*) FROM daily_sku_sales WHERE line_count = 0"
        ).fetchone()[0]
    )
    weekly_rows = int(
        conn.execute("SELECT COUNT(*) FROM weekly_sku_sales").fetchone()[0]
    )
    weekly_zero_filled = int(
        conn.execute(
            "SELECT COUNT(*) FROM weekly_sku_sales WHERE line_count = 0"
        ).fetchone()[0]
    )
    open_weeks = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT week_start FROM calendar_days
                GROUP BY week_start HAVING SUM(is_open) > 0
            )
            """
        ).fetchone()[0]
    )
    fully_closed_weeks = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT week_start FROM calendar_days
                GROUP BY week_start HAVING SUM(is_open) = 0
            )
            """
        ).fetchone()[0]
    )

    open_saturdays = tuple(
        rec.cal_date
        for rec in records
        if rec.is_open and rec.weekday in closed_weekdays
    )
    closed_holidays = tuple(
        (rec.cal_date, rec.closure_reason or "Holiday closure")
        for rec in records
        if rec.day_status == "closed_holiday"
    )
    unexplained_gaps = tuple(
        rec.cal_date for rec in records if rec.day_status == "unexplained_gap"
    )

    cal_summary = CalendarSummary(
        start_date=start_date.isoformat(),
        end_date=end_date.isoformat(),
        total_calendar_days=len(records),
        open_days=sum(1 for rec in records if rec.is_open),
        closed_saturday_days=sum(
            1 for rec in records if rec.day_status == "closed_saturday"
        ),
        closed_holiday_days=len(closed_holidays),
        unexplained_gap_days=len(unexplained_gaps),
        open_saturdays=open_saturdays,
        closed_holidays=closed_holidays,
        unexplained_gaps=unexplained_gaps,
    )

    return AggregateSummary(
        calendar=cal_summary,
        distinct_skus=distinct_skus,
        daily_rows=daily_rows,
        daily_zero_filled_rows=daily_zero_filled,
        weekly_rows=weekly_rows,
        weekly_zero_filled_rows=weekly_zero_filled,
        open_weeks=open_weeks,
        fully_closed_weeks=fully_closed_weeks,
        total_units=demand_units,
    )

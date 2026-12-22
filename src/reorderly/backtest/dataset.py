"""Load weekly SKU demand onto a gap-free Monday calendar grid.

`weekly_sku_sales` omits completely closed weeks (e.g. Christmas/New Year
shutdowns with `open_days = 0`), as documented in ADR-002(c). This module
reconstructs a uniform Monday-to-Sunday weekly grid with explicit `open_days`
and `is_evaluable` flags so lag-52 lookups never drift across closed weeks and
truncated boundary weeks can be excluded from evaluation targets.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

CALENDAR_COLUMNS: tuple[str, ...] = (
    "week_start",
    "week_end",
    "open_days",
    "calendar_days",
    "is_open",
    "is_evaluable",
)

PANEL_COLUMNS: tuple[str, ...] = (
    "stock_code",
    "week_start",
    "open_days",
    "quantity",
)

LOAD_WEEK_CALENDAR_SQL = """
SELECT
    week_start,
    week_end,
    CAST(SUM(is_open) AS INTEGER) AS open_days,
    CAST(COUNT(*) AS INTEGER) AS calendar_days
FROM calendar_days
GROUP BY week_start, week_end
ORDER BY week_start
"""

LOAD_WEEKLY_SALES_SQL = """
SELECT
    stock_code,
    week_start,
    CAST(quantity AS REAL) AS quantity
FROM weekly_sku_sales
ORDER BY stock_code, week_start
"""


@dataclass(frozen=True)
class WeeklyBacktestDataset:
    """Gap-free weekly calendar and per-SKU demand panel ready for backtesting."""

    calendar: pd.DataFrame
    panel: pd.DataFrame


def _fill_monday_calendar_grid(
    raw_calendar: pd.DataFrame,
    *,
    exclude_final_partial_week: bool = True,
) -> pd.DataFrame:
    """Normalize a weekly calendar frame onto every consecutive Monday."""
    if raw_calendar.empty:
        return pd.DataFrame(columns=list(CALENDAR_COLUMNS))

    ordered = raw_calendar.sort_values("week_start").reset_index(drop=True)
    first_monday = dt.date.fromisoformat(str(ordered["week_start"].iloc[0]))
    last_monday = dt.date.fromisoformat(str(ordered["week_start"].iloc[-1]))

    expected_mondays: list[str] = []
    expected_sundays: list[str] = []
    current = first_monday
    while current <= last_monday:
        expected_mondays.append(current.isoformat())
        expected_sundays.append((current + dt.timedelta(days=6)).isoformat())
        current += dt.timedelta(days=7)

    grid = pd.DataFrame(
        {
            "week_start": expected_mondays,
            "week_end": expected_sundays,
        }
    )
    merged = grid.merge(
        ordered[["week_start", "open_days", "calendar_days"]],
        on="week_start",
        how="left",
    )
    merged["open_days"] = merged["open_days"].fillna(0).astype(int)
    merged["calendar_days"] = merged["calendar_days"].fillna(7).astype(int)
    merged["is_open"] = merged["open_days"] > 0
    merged["is_evaluable"] = merged["is_open"].copy()

    if exclude_final_partial_week and len(merged) > 0:
        last_idx = merged.index[-1]
        if int(merged.loc[last_idx, "calendar_days"]) < 7:
            merged.loc[last_idx, "is_evaluable"] = False

    return merged[list(CALENDAR_COLUMNS)].reset_index(drop=True)


def build_weekly_dataset(
    raw_calendar: pd.DataFrame,
    weekly_sales: pd.DataFrame,
    *,
    exclude_final_partial_week: bool = True,
) -> WeeklyBacktestDataset:
    """Build a gap-free Monday weekly panel from calendar and sales DataFrames.

    Each SKU starts at its first observed week and has one row per consecutive
    Monday through the end of the calendar. Closed weeks (`open_days == 0`) are
    explicitly filled with `quantity = 0.0` so calendar offsets (`-52 weeks`)
    always align with the same week of the year.
    """
    calendar = _fill_monday_calendar_grid(
        raw_calendar,
        exclude_final_partial_week=exclude_final_partial_week,
    )
    if calendar.empty or weekly_sales.empty:
        return WeeklyBacktestDataset(
            calendar=calendar,
            panel=pd.DataFrame(columns=list(PANEL_COLUMNS)),
        )

    sales = weekly_sales[["stock_code", "week_start", "quantity"]].copy()
    sales["stock_code"] = sales["stock_code"].astype(str)
    sales["week_start"] = sales["week_start"].astype(str)
    sales["quantity"] = sales["quantity"].astype(float)

    first_weeks = (
        sales.groupby("stock_code", sort=True)["week_start"]
        .min()
        .reset_index(name="first_week")
    )

    week_list = calendar["week_start"].tolist()
    week_to_pos = {week: idx for idx, week in enumerate(week_list)}
    open_days_by_pos = calendar["open_days"].to_numpy()
    n_weeks = len(week_list)

    sku_col: list[str] = []
    week_col: list[str] = []
    open_days_col: list[int] = []
    for row in first_weeks.itertuples(index=False):
        stock_code = str(row.stock_code)
        first_week = str(row.first_week)
        start_pos = week_to_pos.get(first_week)
        if start_pos is None:
            continue
        span = n_weeks - start_pos
        sku_col.extend([stock_code] * span)
        week_col.extend(week_list[start_pos:])
        open_days_col.extend(int(x) for x in open_days_by_pos[start_pos:])

    skeleton = pd.DataFrame(
        {
            "stock_code": sku_col,
            "week_start": week_col,
            "open_days": open_days_col,
        }
    )
    panel = skeleton.merge(
        sales,
        on=["stock_code", "week_start"],
        how="left",
    )
    panel["quantity"] = panel["quantity"].fillna(0.0).astype(float)
    panel["open_days"] = panel["open_days"].astype(int)
    panel = panel.sort_values(["stock_code", "week_start"], kind="mergesort")
    panel = panel[list(PANEL_COLUMNS)].reset_index(drop=True)

    return WeeklyBacktestDataset(calendar=calendar, panel=panel)


def load_weekly_dataset(
    db_path: Path,
    *,
    exclude_final_partial_week: bool = True,
) -> WeeklyBacktestDataset:
    """Load `calendar_days` and `weekly_sku_sales` from SQLite into a weekly dataset."""
    if not db_path.exists():
        raise FileNotFoundError(
            f"SQLite database not found at {db_path}. Run `make data` first."
        )
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        raw_calendar = pd.read_sql_query(LOAD_WEEK_CALENDAR_SQL, conn)
        weekly_sales = pd.read_sql_query(LOAD_WEEKLY_SALES_SQL, conn)
    return build_weekly_dataset(
        raw_calendar,
        weekly_sales,
        exclude_final_partial_week=exclude_final_partial_week,
    )

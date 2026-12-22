"""Unit tests for baseline models, calendar grid construction, and SKU selection."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from reorderly.backtest.config import SkuSelectionConfig
from reorderly.backtest.dataset import build_weekly_dataset
from reorderly.backtest.models import (
    ForecastModel,
    MovingAverageBaseline,
    NaiveBaseline,
    SeasonalNaiveBaseline,
    TargetWeek,
)
from reorderly.backtest.selection import select_eligible_skus


def _monday_range(start: str, count: int) -> list[str]:
    base = dt.date.fromisoformat(start)
    return [(base + dt.timedelta(weeks=i)).isoformat() for i in range(count)]


def test_build_weekly_dataset_fills_closed_weeks_and_excludes_partial_final() -> None:
    # 4 calendar weeks; week 2 is omitted from raw_calendar (closed), week 4 is
    # a truncated 5-day boundary week.
    raw_calendar = pd.DataFrame(
        [
            {
                "week_start": "2010-12-20",
                "week_end": "2010-12-26",
                "open_days": 4,
                "calendar_days": 7,
            },
            # 2010-12-27 is missing -> should be filled as open_days=0, is_open=False
            {
                "week_start": "2011-01-03",
                "week_end": "2011-01-09",
                "open_days": 5,
                "calendar_days": 7,
            },
            {
                "week_start": "2011-01-10",
                "week_end": "2011-01-16",
                "open_days": 5,
                "calendar_days": 5,
            },
        ]
    )
    weekly_sales = pd.DataFrame(
        [
            {"stock_code": "SKU_A", "week_start": "2010-12-20", "quantity": 10.0},
            {"stock_code": "SKU_A", "week_start": "2011-01-03", "quantity": 20.0},
            {"stock_code": "SKU_A", "week_start": "2011-01-10", "quantity": 30.0},
        ]
    )

    ds = build_weekly_dataset(
        raw_calendar, weekly_sales, exclude_final_partial_week=True
    )
    assert ds.calendar["week_start"].tolist() == [
        "2010-12-20",
        "2010-12-27",
        "2011-01-03",
        "2011-01-10",
    ]
    assert ds.calendar["open_days"].tolist() == [4, 0, 5, 5]
    assert ds.calendar["is_open"].tolist() == [True, False, True, True]
    # Closed week (2010-12-27) and partial final week (2011-01-10) are not evaluable.
    assert ds.calendar["is_evaluable"].tolist() == [True, False, True, False]

    # Panel has explicit closed week row with quantity=0.0
    closed_row = ds.panel.loc[ds.panel["week_start"] == "2010-12-27"].iloc[0]
    assert int(closed_row["open_days"]) == 0
    assert float(closed_row["quantity"]) == pytest.approx(0.0)


def test_baselines_satisfy_forecast_model_protocol() -> None:
    for model in (
        NaiveBaseline(),
        SeasonalNaiveBaseline(season_length=52),
        MovingAverageBaseline(window=4),
    ):
        assert isinstance(model, ForecastModel)


def test_naive_and_moving_average_ignore_closed_weeks() -> None:
    # 5 calendar weeks ending on 2011-01-03; 2010-12-27 is closed (open_days=0).
    history = pd.DataFrame(
        [
            {
                "stock_code": "A",
                "week_start": "2010-12-06",
                "open_days": 6,
                "quantity": 10.0,
            },
            {
                "stock_code": "A",
                "week_start": "2010-12-13",
                "open_days": 6,
                "quantity": 20.0,
            },
            {
                "stock_code": "A",
                "week_start": "2010-12-20",
                "open_days": 4,
                "quantity": 30.0,
            },
            {
                "stock_code": "A",
                "week_start": "2010-12-27",
                "open_days": 0,
                "quantity": 0.0,
            },
            {
                "stock_code": "A",
                "week_start": "2011-01-03",
                "open_days": 5,
                "quantity": 40.0,
            },
        ]
    )
    targets = [
        TargetWeek(week_start="2011-01-10", horizon=1, open_days=6),
        TargetWeek(week_start="2011-01-17", horizon=2, open_days=6),
    ]

    naive_preds = NaiveBaseline().predict(history, "2011-01-03", targets)
    assert naive_preds["p50"].tolist() == [40.0, 40.0]
    assert naive_preds["p10"].isna().all()
    assert naive_preds["p90"].isna().all()

    # Last 4 OPEN weeks are [10, 20, 30, 40] -> mean = 25.0 (closed 0 is excluded!).
    ma_preds = MovingAverageBaseline(window=4).predict(history, "2011-01-03", targets)
    assert ma_preds["p50"].tolist() == [25.0, 25.0]

    # If origin itself is a closed week, naive still uses the last open week (30.0).
    closed_origin_hist = history.loc[history["week_start"] <= "2010-12-27"].copy()
    naive_closed = NaiveBaseline().predict(
        closed_origin_hist,
        "2010-12-27",
        [TargetWeek(week_start="2011-01-03", horizon=1, open_days=5)],
    )
    assert naive_closed["p50"].tolist() == [30.0]


def test_seasonal_naive_uses_exact_52_calendar_weeks_across_closed_gaps() -> None:
    # Build 56 consecutive Mondays starting 2009-12-14.
    # Include closed weeks 2009-12-28 (idx 2) and 2010-12-27 (idx 54).
    weeks = _monday_range("2009-12-14", 56)
    rows = []
    for idx, week in enumerate(weeks):
        is_closed = week in {"2009-12-28", "2010-12-27"}
        rows.append(
            {
                "stock_code": "A",
                "week_start": week,
                "open_days": 0 if is_closed else 6,
                "quantity": 0.0 if is_closed else float(100 + idx),
            }
        )
    # History ends at 2011-01-03 (idx 55)
    history = pd.DataFrame(rows)
    # Target 2011-01-10: exact 52 calendar weeks prior is 2010-01-11 (idx 4 -> 104.0).
    # A row-index shift ignoring closed weeks would drift to idx 3 or idx 5.
    targets = [TargetWeek(week_start="2011-01-10", horizon=1, open_days=6)]
    preds = SeasonalNaiveBaseline(season_length=52).predict(
        history, origin="2011-01-03", target_weeks=targets
    )
    assert preds["p50"].tolist() == [pytest.approx(104.0)]

    # Fallback check: when target - 52w lands on closed week 2009-12-28 (idx 2),
    # fall back to the nearest earlier open week 2009-12-21 (idx 1 -> 101.0).
    fallback_hist = history.loc[history["week_start"] <= "2010-12-20"].copy()
    fallback_preds = SeasonalNaiveBaseline(season_length=52).predict(
        fallback_hist,
        origin="2010-12-20",
        target_weeks=[TargetWeek(week_start="2010-12-27", horizon=1, open_days=6)],
    )
    assert fallback_preds["p50"].tolist() == [pytest.approx(101.0)]


def test_sku_selection_filters_segments_and_ignores_future_sales() -> None:
    # 60 Mondays starting 2010-01-04; first_origin is week 52 (idx 51).
    weeks = _monday_range("2010-01-04", 60)
    first_origin = weeks[51]  # 52 calendar weeks inclusive: idx 0..51
    intermittent_weeks = {0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 44, 50}

    rows = []
    for idx, week in enumerate(weeks):
        # STEADY: active every week in history (52/52 = 100%)
        rows.append(
            {
                "stock_code": "STEADY",
                "week_start": week,
                "open_days": 6,
                "quantity": 10.0,
            }
        )
        # MODERATE: active every 2nd week in history (26/52 = 50%)
        rows.append(
            {
                "stock_code": "MODERATE",
                "week_start": week,
                "open_days": 6,
                "quantity": 5.0 if idx % 2 == 0 else 0.0,
            }
        )
        # INTERMITTENT: active in 12 of 52 weeks (~23%), including week 50 (recent)
        rows.append(
            {
                "stock_code": "INTERMITTENT",
                "week_start": week,
                "open_days": 6,
                "quantity": 3.0 if idx in intermittent_weeks else 0.0,
            }
        )
        # DEAD_RECENT: active 15x early (idx 0..14), zero in last 26 weeks.
        # Explodes in the FUTURE (idx >= 52), but past-only filter MUST exclude it.
        rows.append(
            {
                "stock_code": "DEAD_RECENT",
                "week_start": week,
                "open_days": 6,
                "quantity": 10.0 if idx < 15 else (999.0 if idx >= 52 else 0.0),
            }
        )
        # LOW_ACTIVITY: only 4 active weeks in history, explodes in future -> excluded.
        low_qty = 2.0 if idx in {0, 10, 30, 50} else (500.0 if idx >= 52 else 0.0)
        rows.append(
            {
                "stock_code": "LOW_ACTIVITY",
                "week_start": week,
                "open_days": 6,
                "quantity": low_qty,
            }
        )
        # SHORT_HISTORY: launches at idx 20 (32 wks before first_origin) -> excluded.
        if idx >= 20:
            rows.append(
                {
                    "stock_code": "SHORT_HISTORY",
                    "week_start": week,
                    "open_days": 6,
                    "quantity": 20.0,
                }
            )
        # FUTURE_ONLY: launches after first_origin -> not even observed at first_origin.
        if idx >= 53:
            rows.append(
                {
                    "stock_code": "FUTURE_ONLY",
                    "week_start": week,
                    "open_days": 6,
                    "quantity": 50.0,
                }
            )

    panel = pd.DataFrame(rows)
    summary = select_eligible_skus(panel, first_origin, SkuSelectionConfig())

    assert summary.total_skus_observed == 6  # FUTURE_ONLY not observed <= first_origin
    assert summary.eligible_stock_codes == ("INTERMITTENT", "MODERATE", "STEADY")
    assert summary.excluded_insufficient_history == 1  # SHORT_HISTORY
    assert summary.excluded_insufficient_activity == 1  # LOW_ACTIVITY
    assert summary.excluded_inactive_recently == 1  # DEAD_RECENT
    assert summary.segment_map() == {
        "INTERMITTENT": "intermittent",
        "MODERATE": "moderate",
        "STEADY": "steady",
    }
    assert summary.segment_counts == {"intermittent": 1, "moderate": 1, "steady": 1}

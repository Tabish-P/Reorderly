"""Strict leakage-proof and hand-verified unit tests for backtest ML features."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest

from reorderly.backtest.features import (
    FEATURE_COLUMNS,
    FEATURE_DESCRIPTIONS,
    build_prediction_frame,
    build_training_frame,
)
from reorderly.backtest.models import TargetWeek


def _make_multi_sku_panel(
    start_monday: str = "2009-12-07",
    num_weeks: int = 72,
) -> tuple[list[str], pd.DataFrame]:
    """Create a realistic gap-free multi-SKU panel with 2 closed Christmas weeks."""
    base = dt.date.fromisoformat(start_monday)
    weeks = [(base + dt.timedelta(weeks=i)).isoformat() for i in range(num_weeks)]
    closed_weeks = {"2009-12-28", "2010-12-27"}

    rows: list[dict[str, object]] = []
    for idx, week in enumerate(weeks):
        is_closed = week in closed_weeks
        open_days = 0 if is_closed else (5 if idx % 10 == 0 else 6)

        # STEADY: sells every open week with distinct per-week values for exact checks.
        rows.append(
            {
                "stock_code": "STEADY_SKU",
                "week_start": week,
                "open_days": open_days,
                "quantity": 0.0 if is_closed else float(100 + idx),
            }
        )
        # MODERATE: sells roughly half the open weeks.
        rows.append(
            {
                "stock_code": "MODERATE_SKU",
                "week_start": week,
                "open_days": open_days,
                "quantity": 0.0 if (is_closed or idx % 2 == 1) else float(20 + idx % 7),
            }
        )
        # INTERMITTENT: sells every 5th week (20% active rate).
        rows.append(
            {
                "stock_code": "INTERMITTENT_SKU",
                "week_start": week,
                "open_days": open_days,
                "quantity": 0.0 if (is_closed or idx % 5 != 0) else float(15 + idx % 4),
            }
        )

    return weeks, pd.DataFrame(rows)


def test_feature_columns_are_explicitly_documented() -> None:
    assert len(FEATURE_COLUMNS) == len(FEATURE_DESCRIPTIONS)
    assert set(FEATURE_COLUMNS) == set(FEATURE_DESCRIPTIONS.keys())
    assert len(FEATURE_COLUMNS) == len(set(FEATURE_COLUMNS))
    for col in FEATURE_COLUMNS:
        desc = FEATURE_DESCRIPTIONS[col]
        assert isinstance(desc, str)
        assert len(desc.strip()) >= 15


def test_mutating_rows_after_origin_causes_zero_change_to_train_or_predict() -> None:
    """Any mutation strictly after `origin` leaves ALL features bit-for-bit equal."""
    weeks, clean_panel = _make_multi_sku_panel(num_weeks=72)
    origin_idx = 62  # leaves 9 future weeks after origin
    origin = weeks[origin_idx]
    targets = [
        TargetWeek(week_start=weeks[origin_idx + h], horizon=h, open_days=6)
        for h in range(1, 5)
    ]

    clean_train = build_training_frame(
        clean_panel, origin=origin, horizons=(1, 2, 3, 4)
    )
    clean_pred = build_prediction_frame(
        clean_panel, origin=origin, target_weeks=targets
    )

    # Catastrophically mutate EVERY row strictly after `origin`:
    # - extreme demand spikes and negative values
    # - flipped open_days
    # - inject brand-new future-only sentinel SKU
    mutated_panel = clean_panel.copy()
    future_mask = mutated_panel["week_start"] > origin
    assert int(future_mask.sum()) > 0
    mutated_panel.loc[future_mask, "quantity"] = 999_999.0
    mutated_panel.loc[future_mask, "open_days"] = 1
    sentinel_rows = pd.DataFrame(
        [
            {
                "stock_code": "FUTURE_SENTINEL",
                "week_start": w,
                "open_days": 6,
                "quantity": 777_777.0,
            }
            for w in weeks[origin_idx + 1 :]
        ]
    )
    mutated_panel = pd.concat([mutated_panel, sentinel_rows], ignore_index=True)

    mutated_train = build_training_frame(
        mutated_panel, origin=origin, horizons=(1, 2, 3, 4)
    )
    mutated_pred = build_prediction_frame(
        mutated_panel, origin=origin, target_weeks=targets
    )

    assert not clean_train.empty
    assert not clean_pred.empty
    assert str(clean_train["target_week"].max()) <= origin
    assert str(clean_train["cutoff_week"].max()) < origin
    assert "FUTURE_SENTINEL" not in set(mutated_train["stock_code"])
    assert "FUTURE_SENTINEL" not in set(mutated_pred["stock_code"])

    pd.testing.assert_frame_equal(clean_train, mutated_train, check_exact=True)
    pd.testing.assert_frame_equal(clean_pred, mutated_pred, check_exact=True)


def test_internal_training_cutoffs_do_not_leak_later_in_sample_weeks() -> None:
    """Mutating rows in `(cutoff, origin]` leaves ALL features at `cutoff` identical.

    This proves that rolling windows, expanding SKU mean/std/active_rate/recency/
    segment_code, and all lags never peek ahead even within the training window.
    """
    weeks, clean_panel = _make_multi_sku_panel(num_weeks=72)
    origin = weeks[64]
    earlier_cutoff = weeks[56]

    clean_train = build_training_frame(
        clean_panel, origin=origin, horizons=(1, 2, 3, 4)
    )

    mutated_panel = clean_panel.copy()
    between_mask = (mutated_panel["week_start"] > earlier_cutoff) & (
        mutated_panel["week_start"] <= origin
    )
    assert int(between_mask.sum()) > 0
    mutated_panel.loc[between_mask, "quantity"] = 555_555.0

    mutated_train = build_training_frame(
        mutated_panel, origin=origin, horizons=(1, 2, 3, 4)
    )

    feature_cols = ["stock_code", "cutoff_week", "target_week", *FEATURE_COLUMNS]
    clean_slice = clean_train.loc[
        clean_train["cutoff_week"] == earlier_cutoff, feature_cols
    ].reset_index(drop=True)
    mutated_slice = mutated_train.loc[
        mutated_train["cutoff_week"] == earlier_cutoff, feature_cols
    ].reset_index(drop=True)

    assert len(clean_slice) == 3 * 4  # 3 SKUs x 4 horizons
    pd.testing.assert_frame_equal(clean_slice, mutated_slice, check_exact=True)


def test_hand_computed_lags_rolling_closed_weeks_and_sku_stats() -> None:
    """Verify exact values for lags, lag_52, closed-week masking, and SKU stats."""
    weeks, panel = _make_multi_sku_panel(start_monday="2009-12-07", num_weeks=64)
    # Closed weeks are 2009-12-28 (idx 3) and 2010-12-27 (idx 55).
    # Pick origin = 2011-01-03 (idx 56): 1 week after Christmas 2010 closure!
    origin_idx = 56
    origin = weeks[origin_idx]
    assert origin == "2011-01-03"
    assert weeks[origin_idx - 1] == "2010-12-27"  # closed!
    assert weeks[3] == "2009-12-28"  # closed!

    targets = [
        TargetWeek(week_start=weeks[origin_idx + h], horizon=h, open_days=6)
        for h in range(1, 5)
    ]
    pred_df = build_prediction_frame(panel, origin=origin, target_weeks=targets)

    # Inspect STEADY_SKU at h=1 (target_week = 2011-01-10, idx 57):
    # Open quantities at idx 53..56:
    #   idx 53 (2010-12-13): 153.0
    #   idx 54 (2010-12-20): 154.0
    #   idx 55 (2010-12-27): CLOSED (masked to NaN, NOT 0.0!)
    #   idx 56 (2011-01-03, origin): 156.0
    row_h1 = pred_df.loc[
        (pred_df["stock_code"] == "STEADY_SKU") & (pred_df["horizon"] == 1.0)
    ].iloc[0]

    assert float(row_h1["lag_1"]) == pytest.approx(156.0)
    assert math.isnan(float(row_h1["lag_2"]))  # origin - 1w is closed week 2010-12-27
    assert float(row_h1["lag_4"]) == pytest.approx(153.0)  # origin - 3w = idx 53
    assert float(row_h1["lag_8"]) == pytest.approx(149.0)  # origin - 7w = idx 49
    assert float(row_h1["lag_13"]) == pytest.approx(144.0)  # origin - 12w = idx 44

    # target_week = 2011-01-10 (idx 57) -> -52w = 2010-01-11 (idx 5) -> qty = 105.0
    assert float(row_h1["lag_52"]) == pytest.approx(105.0)
    # Check h=2 aligns to target_week - 52w = idx 6 -> qty = 106.0
    row_h2 = pred_df.loc[
        (pred_df["stock_code"] == "STEADY_SKU") & (pred_df["horizon"] == 2.0)
    ].iloc[0]
    assert float(row_h2["lag_52"]) == pytest.approx(106.0)

    # Trailing 4 calendar weeks at idx 56 are idx [53, 54, 55(closed), 56].
    # Open values are [153.0, 154.0, 156.0] (closed week excluded!).
    expected_vals = np.array([153.0, 154.0, 156.0], dtype=np.float64)
    assert float(row_h1["rolling_mean_4w"]) == pytest.approx(
        float(np.mean(expected_vals))
    )
    assert float(row_h1["rolling_std_4w"]) == pytest.approx(
        float(np.std(expected_vals, ddof=0))
    )
    assert float(row_h1["rolling_nonzero_rate_4w"]) == pytest.approx(1.0)

    # Expanding SKU summary strictly <= idx 56 (57 calendar weeks, 55 open weeks).
    open_vals = np.array(
        [100.0 + i for i in range(57) if i not in {3, 55}], dtype=np.float64
    )
    assert float(row_h1["sku_hist_mean"]) == pytest.approx(float(np.mean(open_vals)))
    assert float(row_h1["sku_hist_std"]) == pytest.approx(
        float(np.std(open_vals, ddof=0))
    )
    assert float(row_h1["sku_hist_active_rate"]) == pytest.approx(1.0)
    assert float(row_h1["sku_hist_weeks"]) == pytest.approx(57.0)
    assert float(row_h1["sku_weeks_since_last_sale"]) == pytest.approx(0.0)
    assert float(row_h1["sku_segment_code"]) == pytest.approx(2.0)  # steady

    # Target calendar features for 2011-01-10 (ISO week 2, month 1).
    expected_angle = 2.0 * math.pi * (dt.date(2011, 1, 10).isocalendar().week / 52.0)
    assert float(row_h1["target_open_days"]) == pytest.approx(6.0)
    assert float(row_h1["target_month"]) == pytest.approx(1.0)
    assert float(row_h1["week_of_year_sin"]) == pytest.approx(math.sin(expected_angle))
    assert float(row_h1["week_of_year_cos"]) == pytest.approx(math.cos(expected_angle))

    # Check segment codes and recency for MODERATE and INTERMITTENT at idx 56.
    # INTERMITTENT sells on idx % 5 == 0 (last open sale <= 56 is idx 50; 55 closed).
    mod_row = pred_df.loc[
        (pred_df["stock_code"] == "MODERATE_SKU") & (pred_df["horizon"] == 1.0)
    ].iloc[0]
    int_row = pred_df.loc[
        (pred_df["stock_code"] == "INTERMITTENT_SKU") & (pred_df["horizon"] == 1.0)
    ].iloc[0]
    assert float(mod_row["sku_segment_code"]) == pytest.approx(1.0)
    assert float(int_row["sku_segment_code"]) == pytest.approx(0.0)
    assert float(int_row["sku_weeks_since_last_sale"]) == pytest.approx(6.0)


def test_training_excludes_closed_targets_and_blocks_horizon_over_52_lag_leak() -> None:
    weeks, panel = _make_multi_sku_panel(start_monday="2009-12-07", num_weeks=64)
    origin = weeks[60]

    train_df = build_training_frame(panel, origin=origin, horizons=(1, 2, 3, 4))
    # Closed weeks must never appear as supervised training targets.
    assert "2009-12-28" not in set(train_df["target_week"])
    assert "2010-12-27" not in set(train_df["target_week"])
    assert (train_df["target_open_days"] > 0.0).all()

    # Even if a caller asks for horizon=55, target_week - 52w = origin + 3w > origin,
    # so lag_52 MUST be masked to NaN (never peeking past origin).
    far_target_week = (
        dt.date.fromisoformat(origin) + dt.timedelta(weeks=55)
    ).isoformat()
    pred_far = build_prediction_frame(
        panel,
        origin=origin,
        target_weeks=[TargetWeek(week_start=far_target_week, horizon=55, open_days=6)],
    )
    assert pred_far["lag_52"].isna().all()


def test_gapped_history_is_normalized_onto_calendar_mondays() -> None:
    """Omitting a closed week from raw history still produces exact calendar lags."""
    weeks, full_panel = _make_multi_sku_panel(start_monday="2009-12-07", num_weeks=60)
    origin = weeks[56]
    targets = [TargetWeek(week_start=weeks[57], horizon=1, open_days=6)]

    # Drop the closed week rows completely from the input DataFrame.
    gapped_panel = full_panel.loc[full_panel["open_days"] > 0].copy()

    full_pred = build_prediction_frame(full_panel, origin=origin, target_weeks=targets)
    gapped_pred = build_prediction_frame(
        gapped_panel, origin=origin, target_weeks=targets
    )
    pd.testing.assert_frame_equal(full_pred, gapped_pred, check_exact=True)

"""Leakage-proof, hand-verified, and deterministic end-to-end backtest tests."""

from __future__ import annotations

import contextlib
import datetime as dt
import math
import sqlite3
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import pytest

from conftest import SyntheticSaleRow, build_synthetic_api_db
from reorderly.backtest.cli import main as backtest_cli_main
from reorderly.backtest.config import BacktestConfig, SkuSelectionConfig
from reorderly.backtest.dataset import WeeklyBacktestDataset, build_weekly_dataset
from reorderly.backtest.models import PREDICTION_COLUMNS, TargetWeek
from reorderly.backtest.runner import (
    default_baseline_models,
    run_backtest,
    run_backtest_from_db,
)


def _make_synthetic_dataset(
    start_monday: str = "2010-01-04",
    num_weeks: int = 64,
    *,
    include_constant_sku: bool = False,
) -> WeeklyBacktestDataset:
    """Create a deterministic 64-week synthetic weekly dataset with 2+ SKUs."""
    base = dt.date.fromisoformat(start_monday)
    cal_rows = []
    sales_rows = []
    for idx in range(num_weeks):
        monday = base + dt.timedelta(weeks=idx)
        sunday = monday + dt.timedelta(days=6)
        week_str = monday.isoformat()
        cal_rows.append(
            {
                "week_start": week_str,
                "week_end": sunday.isoformat(),
                "open_days": 6,
                "calendar_days": 7,
            }
        )
        # SKU_A: cyclical 10, 20, 30, 40 pattern (in-sample diffs vary cleanly)
        sales_rows.append(
            {
                "stock_code": "SKU_A",
                "week_start": week_str,
                "quantity": float(10 * ((idx % 4) + 1)),
            }
        )
        # SKU_B: intermittent steady-ish series
        sales_rows.append(
            {
                "stock_code": "SKU_B",
                "week_start": week_str,
                "quantity": float(8 if idx % 2 == 0 else 0),
            }
        )
        if include_constant_sku:
            # SKU_FLAT: constant 5.0 every week -> in-sample naive MAE == 0.0
            sales_rows.append(
                {
                    "stock_code": "SKU_FLAT",
                    "week_start": week_str,
                    "quantity": 5.0,
                }
            )

    return build_weekly_dataset(
        pd.DataFrame(cal_rows),
        pd.DataFrame(sales_rows),
        exclude_final_partial_week=False,
    )


class _SpyForecastModel:
    """Spy model that records every origin call and asserts strict `<= origin`."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, tuple[str, ...]]] = []

    @property
    def name(self) -> str:
        return "spy_model"

    def predict(
        self,
        history: pd.DataFrame,
        origin: str,
        target_weeks: Sequence[TargetWeek],
        seed: int = 42,
    ) -> pd.DataFrame:
        _ = seed
        max_hist_week = str(history["week_start"].max())
        assert max_hist_week <= origin, (
            f"Leakage detected! Saw history week {max_hist_week} > origin {origin}"
        )
        for target in target_weeks:
            assert target.week_start > origin
        self.calls.append(
            (origin, max_hist_week, tuple(t.week_start for t in target_weeks))
        )

        # Mutate history in-place deliberately to verify runner isolates copies.
        history["quantity"] = -9999.0

        skus = sorted(history["stock_code"].astype(str).unique().tolist())
        rows = [
            (sku, t.week_start, t.horizon, 10.0, None, None)
            for sku in skus
            for t in target_weeks
        ]
        return pd.DataFrame(rows, columns=list(PREDICTION_COLUMNS))


def test_leakage_proof_spy_model_never_sees_future_rows() -> None:
    dataset = _make_synthetic_dataset(num_weeks=64)
    weeks = dataset.calendar["week_start"].tolist()
    origins = (weeks[51], weeks[55], weeks[59])
    config = BacktestConfig(
        horizon=4,
        origins=origins,
        selection=SkuSelectionConfig(min_history_weeks=52, min_active_weeks=10),
    )

    spy = _SpyForecastModel()
    models = (spy, *default_baseline_models(config))
    result = run_backtest(dataset, config, models=models)

    assert len(spy.calls) == 3
    for origin, max_seen, target_wks in spy.calls:
        assert max_seen == origin
        assert len(target_wks) == 4
        assert all(w > origin for w in target_wks)

    # Confirm the spy's in-place mutation of `history` did not corrupt baselines.
    naive_rows = result.forecasts.loc[result.forecasts["model"] == "naive"]
    assert (naive_rows["p50"] >= 0.0).all()


def test_leakage_proof_canary_future_mutation_invariance() -> None:
    """Mutating future rows after `origin_1` leaves origin_1 predictions identical."""
    clean_dataset = _make_synthetic_dataset(num_weeks=64)
    weeks = clean_dataset.calendar["week_start"].tolist()
    origin_1 = weeks[51]
    origin_2 = weeks[55]

    config = BacktestConfig(
        horizon=4,
        origins=(origin_1, origin_2),
        selection=SkuSelectionConfig(min_history_weeks=52, min_active_weeks=10),
    )

    clean_result = run_backtest(clean_dataset, config)

    # Corrupt EVERY row strictly after origin_1 AND inject a future-only sentinel SKU.
    mutated_panel = clean_dataset.panel.copy()
    mutated_panel.loc[mutated_panel["week_start"] > origin_1, "quantity"] = 999_999.0
    sentinel_rows = pd.DataFrame(
        [
            {
                "stock_code": "SENTINEL_FUTURE_SKU",
                "week_start": week,
                "open_days": 6,
                "quantity": 888_888.0,
            }
            for week in weeks[52:]
        ]
    )
    mutated_panel = pd.concat([mutated_panel, sentinel_rows], ignore_index=True)
    mutated_dataset = WeeklyBacktestDataset(
        calendar=clean_dataset.calendar.copy(),
        panel=mutated_panel,
    )

    mutated_result = run_backtest(mutated_dataset, config)

    # SKU selection & segments must be identical (computed strictly <= first_origin).
    assert (
        mutated_result.selection.eligible_stock_codes
        == clean_result.selection.eligible_stock_codes
    )
    assert (
        mutated_result.selection.segment_map() == clean_result.selection.segment_map()
    )

    # At origin_1, every model's predictions AND in-sample MASE scale must be
    # bit-for-bit identical despite extreme future corruption!
    clean_o1 = clean_result.forecasts.loc[
        clean_result.forecasts["origin"] == origin_1,
        ["model", "stock_code", "target_week", "p50", "in_sample_scale"],
    ].reset_index(drop=True)
    mutated_o1 = mutated_result.forecasts.loc[
        mutated_result.forecasts["origin"] == origin_1,
        ["model", "stock_code", "target_week", "p50", "in_sample_scale"],
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(clean_o1, mutated_o1, check_exact=True)


def test_harness_hand_computed_summary_and_zero_scale_edge_case() -> None:
    # Single-origin, horizon=2 synthetic series where every metric is verified by hand.
    # 6 weeks: [10, 20, 10, 20] (history <= origin = week 3) -> [30, 10] (targets)
    base = dt.date(2010, 1, 4)
    weeks = [(base + dt.timedelta(weeks=i)).isoformat() for i in range(6)]
    cal = pd.DataFrame(
        [
            {
                "week_start": w,
                "week_end": (
                    dt.date.fromisoformat(w) + dt.timedelta(days=6)
                ).isoformat(),
                "open_days": 6,
                "calendar_days": 7,
            }
            for w in weeks
        ]
    )
    sales = pd.DataFrame(
        [
            # SKU_1: history [10, 20, 10, 20] -> diffs [10, 10, 10] -> scale = 10.0
            # Targets: [30, 10]. Naive predicts [20, 20].
            # Abs errors: 10, 10 -> sum=20, MAE=10 -> MASE = 10/10 = 1.0
            # Signed errors: (20-30)=-10, (20-10)=+10 -> sum=0.
            {"stock_code": "SKU_1", "week_start": weeks[0], "quantity": 10.0},
            {"stock_code": "SKU_1", "week_start": weeks[1], "quantity": 20.0},
            {"stock_code": "SKU_1", "week_start": weeks[2], "quantity": 10.0},
            {"stock_code": "SKU_1", "week_start": weeks[3], "quantity": 20.0},
            {"stock_code": "SKU_1", "week_start": weeks[4], "quantity": 30.0},
            {"stock_code": "SKU_1", "week_start": weeks[5], "quantity": 10.0},
            # SKU_FLAT: history [5, 5, 5, 5] -> scale = 0.0 (skipped for MASE!)
            # Targets: [5, 15]. Naive predicts [5, 5].
            # Abs errors: |5-5|=0, |15-5|=10 -> sum=10. Signed errors: 0 + (-10) = -10.
            {"stock_code": "SKU_FLAT", "week_start": weeks[0], "quantity": 5.0},
            {"stock_code": "SKU_FLAT", "week_start": weeks[1], "quantity": 5.0},
            {"stock_code": "SKU_FLAT", "week_start": weeks[2], "quantity": 5.0},
            {"stock_code": "SKU_FLAT", "week_start": weeks[3], "quantity": 5.0},
            {"stock_code": "SKU_FLAT", "week_start": weeks[4], "quantity": 5.0},
            {"stock_code": "SKU_FLAT", "week_start": weeks[5], "quantity": 15.0},
        ]
    )
    ds = build_weekly_dataset(cal, sales, exclude_final_partial_week=False)
    config = BacktestConfig(
        horizon=2,
        origins=(weeks[3],),
        moving_average_window=4,
        seasonal_period_weeks=4,
        selection=SkuSelectionConfig(
            min_history_weeks=4,
            min_active_weeks=4,
            recent_window_weeks=4,
            min_recent_active_weeks=1,
        ),
    )

    result = run_backtest(ds, config)
    naive_all = result.summary.loc[
        (result.summary["model"] == "naive") & (result.summary["segment"] == "all")
    ].iloc[0]

    # Combined across SKU_1 and SKU_FLAT:
    # total_actual = (30 + 10) + (5 + 15) = 60
    # total_abs_error = 20 + 10 = 30  -> WAPE = 30 / 60 = 0.50
    # total_signed_error = 0 + (-10) = -10 -> bias = -10 / 60 = -1/6
    # MASE: 1 valid pair (SKU_1 = 1.0), 1 skipped zero-scale pair (SKU_FLAT)
    assert float(naive_all["wape"]) == pytest.approx(0.50)
    assert float(naive_all["bias"]) == pytest.approx(-10.0 / 60.0)
    assert float(naive_all["mase"]) == pytest.approx(1.0)
    assert int(naive_all["mase_valid_pairs"]) == 1
    assert int(naive_all["mase_skipped_zero_scale"]) == 1
    assert not math.isnan(float(naive_all["mase"]))


def test_deterministic_rerun_and_sqlite_persistence_and_cli(tmp_path: Path) -> None:
    # Build a small synthetic SQLite DB using production ETL schema (12 weeks).
    base = dt.date(2010, 2, 1)  # Monday
    sale_rows: list[SyntheticSaleRow] = []
    for idx in range(12):
        day = base + dt.timedelta(weeks=idx)
        sale_rows.append(
            SyntheticSaleRow(
                invoice=f"500{idx:03d}",
                stock_code="85123A",
                description="HEART HOLDER",
                quantity=10 + (idx % 3) * 5,
                invoice_date=f"{day.isoformat()} 10:00:00",
                price=2.5,
            )
        )
        sale_rows.append(
            SyntheticSaleRow(
                invoice=f"600{idx:03d}",
                stock_code="22423",
                description="CAKESTAND",
                quantity=4 + (idx % 2) * 4,
                invoice_date=f"{day.isoformat()} 11:00:00",
                price=12.0,
            )
        )

    db_path = build_synthetic_api_db(tmp_path / "synthetic.db", rows=sale_rows)
    origin_1 = (base + dt.timedelta(weeks=5)).isoformat()
    origin_2 = (base + dt.timedelta(weeks=7)).isoformat()

    def _run_once(tag: str) -> tuple[bytes, bytes]:
        f_csv = tmp_path / f"forecasts_{tag}.csv"
        s_csv = tmp_path / f"summary_{tag}.csv"
        cfg = BacktestConfig(
            db_path=db_path,
            forecasts_csv_path=f_csv,
            summary_csv_path=s_csv,
            write_to_sqlite=True,
            horizon=2,
            origins=(origin_1, origin_2),
            exclude_final_partial_week=True,
            seed=42,
            moving_average_window=3,
            seasonal_period_weeks=4,
            selection=SkuSelectionConfig(
                min_history_weeks=6,
                min_active_weeks=4,
                recent_window_weeks=4,
                min_recent_active_weeks=1,
            ),
        )
        run_backtest_from_db(cfg)
        return f_csv.read_bytes(), s_csv.read_bytes()

    f_bytes_1, s_bytes_1 = _run_once("run1")
    f_bytes_2, s_bytes_2 = _run_once("run2")

    assert f_bytes_1 == f_bytes_2
    assert s_bytes_1 == s_bytes_2

    # Verify optional SQLite persistence created both tables cleanly.
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        f_count = int(
            conn.execute("SELECT COUNT(*) FROM backtest_forecasts").fetchone()[0]
        )
        s_count = int(
            conn.execute("SELECT COUNT(*) FROM backtest_summary").fetchone()[0]
        )
    assert f_count > 0
    assert s_count > 0

    # CLI smoke test on missing DB returns clear non-zero exit code without crashing.
    exit_code = backtest_cli_main(["--db-path", str(tmp_path / "missing.db")])
    assert exit_code == 1

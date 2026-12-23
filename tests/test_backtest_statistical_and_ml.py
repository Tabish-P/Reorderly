"""Fast unit tests for AutoETS, AutoARIMA, and LightGBM quantile models."""

from __future__ import annotations

import datetime as dt
import math

import pandas as pd

from reorderly.backtest.config import BacktestConfig, SkuSelectionConfig
from reorderly.backtest.dataset import WeeklyBacktestDataset, build_weekly_dataset
from reorderly.backtest.ml import LightGBMQuantileModel
from reorderly.backtest.models import ForecastModel, TargetWeek
from reorderly.backtest.runner import default_baseline_models, run_backtest
from reorderly.backtest.statistical import AutoARIMAModel, AutoETSModel


def _make_segmented_synthetic_dataset(
    start_monday: str = "2009-12-07",
    num_weeks: int = 66,
) -> WeeklyBacktestDataset:
    """Create a 3-SKU dataset spanning steady, moderate, and intermittent segments.

    Includes two closed Christmas weeks (`2009-12-28`, `2010-12-27`) so both
    `statsforecast` interpolation and LightGBM closed-week masking are exercised.
    """
    base = dt.date.fromisoformat(start_monday)
    closed_weeks = {"2009-12-28", "2010-12-27"}
    cal_rows: list[dict[str, object]] = []
    sales_rows: list[dict[str, object]] = []

    for idx in range(num_weeks):
        monday = base + dt.timedelta(weeks=idx)
        sunday = monday + dt.timedelta(days=6)
        week_str = monday.isoformat()
        is_closed = week_str in closed_weeks
        cal_rows.append(
            {
                "week_start": week_str,
                "week_end": sunday.isoformat(),
                "open_days": 0 if is_closed else 6,
                "calendar_days": 7,
            }
        )
        if is_closed:
            continue

        # STEADY: active 100% of open weeks with gentle wave pattern
        sales_rows.append(
            {
                "stock_code": "SKU_STEADY",
                "week_start": week_str,
                "quantity": float(25 + (idx % 4) * 5 + (idx // 10)),
            }
        )
        # MODERATE: active 50% of open weeks
        sales_rows.append(
            {
                "stock_code": "SKU_MODERATE",
                "week_start": week_str,
                "quantity": float(12 + (idx % 3) * 4 if idx % 2 == 0 else 0),
            }
        )
        # INTERMITTENT: active ~20% of open weeks
        sales_rows.append(
            {
                "stock_code": "SKU_INTERMITTENT",
                "week_start": week_str,
                "quantity": float(8 + (idx % 2) * 4 if idx % 5 == 0 else 0),
            }
        )

    return build_weekly_dataset(
        pd.DataFrame(cal_rows),
        pd.DataFrame(sales_rows),
        exclude_final_partial_week=False,
    )


def _fast_new_models() -> tuple[ForecastModel, ...]:
    return (
        AutoETSModel(season_length=1, n_jobs=1),
        AutoARIMAModel(season_length=1, stepwise=True, approximation=True, n_jobs=1),
        LightGBMQuantileModel(n_estimators=20, min_child_samples=5, n_jobs=1),
    )


def test_new_models_satisfy_forecast_model_protocol() -> None:
    for model in _fast_new_models():
        assert isinstance(model, ForecastModel)


def test_all_six_models_end_to_end_quantiles_coverage_and_runtime() -> None:
    dataset = _make_segmented_synthetic_dataset(num_weeks=66)
    weeks = dataset.calendar["week_start"].tolist()
    origins = (weeks[56], weeks[60])
    config = BacktestConfig(
        horizon=4,
        origins=origins,
        selection=SkuSelectionConfig(
            min_history_weeks=52,
            min_active_weeks=10,
            recent_window_weeks=26,
            min_recent_active_weeks=1,
        ),
    )

    models = (*default_baseline_models(config), *_fast_new_models())
    result = run_backtest(dataset, config, models=models)

    expected_models = {
        "naive",
        "seasonal_naive",
        "moving_average",
        "auto_ets",
        "auto_arima",
        "lightgbm",
    }
    assert set(result.forecasts["model"].unique()) == expected_models
    # 6 models x 2 origins x 3 SKUs x 4 horizons = 144 rows
    assert len(result.forecasts) == 6 * 2 * 3 * 4

    prob_models = {"auto_ets", "auto_arima", "lightgbm"}
    baseline_models = {"naive", "seasonal_naive", "moving_average"}

    for model_name in prob_models:
        sub = result.forecasts.loc[result.forecasts["model"] == model_name]
        assert sub["p10"].notna().all()
        assert sub["p50"].notna().all()
        assert sub["p90"].notna().all()
        assert (sub["p10"] >= 0.0).all()
        assert (sub["p50"] >= sub["p10"]).all()
        assert (sub["p90"] >= sub["p50"]).all()

        # Verify summary metrics overall and across all 3 segments.
        m_sum = result.summary.loc[result.summary["model"] == model_name]
        assert set(m_sum["segment"]) == {"all", "steady", "moderate", "intermittent"}
        for cov in m_sum["coverage_80"].astype(float).tolist():
            assert 0.0 <= cov <= 1.0

        all_row = m_sum.loc[m_sum["segment"] == "all"].iloc[0]
        seg_rows = m_sum.loc[m_sum["segment"] != "all"]
        assert float(all_row["runtime_seconds"]) > 0.0
        assert seg_rows["runtime_seconds"].isna().all()
        assert int(all_row["quantile_fixups"]) == int(seg_rows["quantile_fixups"].sum())

    for model_name in baseline_models:
        m_sum = result.summary.loc[result.summary["model"] == model_name]
        assert m_sum["coverage_80"].isna().all()
        all_row = m_sum.loc[m_sum["segment"] == "all"].iloc[0]
        assert float(all_row["runtime_seconds"]) >= 0.0


def test_new_models_are_deterministic_and_leakage_proof() -> None:
    clean_ds = _make_segmented_synthetic_dataset(num_weeks=66)
    weeks = clean_ds.calendar["week_start"].tolist()
    origin_1 = weeks[56]
    origin_2 = weeks[60]
    config = BacktestConfig(
        horizon=4,
        origins=(origin_1, origin_2),
        seed=42,
        selection=SkuSelectionConfig(min_history_weeks=52, min_active_weeks=10),
    )

    res_1 = run_backtest(clean_ds, config, models=_fast_new_models())
    res_2 = run_backtest(clean_ds, config, models=_fast_new_models())

    # Exact bit-for-bit determinism across repeated runs.
    pd.testing.assert_frame_equal(res_1.forecasts, res_2.forecasts, check_exact=True)

    # Leakage canary: corrupt EVERY row strictly after origin_1.
    mutated_panel = clean_ds.panel.copy()
    mutated_panel.loc[mutated_panel["week_start"] > origin_1, "quantity"] = 999_999.0
    mutated_ds = WeeklyBacktestDataset(
        calendar=clean_ds.calendar.copy(),
        panel=mutated_panel,
    )
    res_mut = run_backtest(mutated_ds, config, models=_fast_new_models())

    cols = ["model", "stock_code", "target_week", "p10", "p50", "p90"]
    clean_o1 = res_1.forecasts.loc[
        res_1.forecasts["origin"] == origin_1, cols
    ].reset_index(drop=True)
    mut_o1 = res_mut.forecasts.loc[
        res_mut.forecasts["origin"] == origin_1, cols
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(clean_o1, mut_o1, check_exact=True)


def test_edge_cases_constant_short_and_closed_targets() -> None:
    # 1. Constant SKU + ultra-short SKU + closed target week.
    base = dt.date(2010, 1, 4)
    weeks = [(base + dt.timedelta(weeks=i)).isoformat() for i in range(10)]
    rows: list[dict[str, object]] = []
    for idx, w in enumerate(weeks):
        rows.append(
            {
                "stock_code": "CONST_SKU",
                "week_start": w,
                "open_days": 6,
                "quantity": 7.0,
            }
        )
        if idx >= 8:  # Only 2 observations -> triggers statsforecast fallback
            rows.append(
                {
                    "stock_code": "SHORT_SKU",
                    "week_start": w,
                    "open_days": 6,
                    "quantity": 12.0,
                }
            )
    history = pd.DataFrame(rows)
    origin = weeks[-1]
    next_open = (base + dt.timedelta(weeks=10)).isoformat()
    next_closed = (base + dt.timedelta(weeks=11)).isoformat()
    targets = [
        TargetWeek(week_start=next_open, horizon=1, open_days=6),
        TargetWeek(week_start=next_closed, horizon=2, open_days=0),
    ]

    for model in _fast_new_models():
        preds = model.predict(history, origin=origin, target_weeks=targets, seed=42)
        assert len(preds) == 4
        assert preds["p50"].notna().all()
        assert preds["p10"].notna().all()
        assert preds["p90"].notna().all()
        assert all(math.isfinite(x) for x in preds["p50"].tolist())
        # Closed target week must output exact 0.0 across p10, p50, p90.
        closed_rows = preds.loc[preds["target_week"] == next_closed]
        assert (closed_rows["p50"] == 0.0).all()
        assert (closed_rows["p10"] == 0.0).all()
        assert (closed_rows["p90"] == 0.0).all()

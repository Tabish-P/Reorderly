"""Leakage-proof rolling-origin weekly backtest harness and baselines."""

from reorderly.backtest.config import (
    DEFAULT_BACKTEST_CONFIG,
    DEFAULT_BACKTEST_ORIGINS,
    DEFAULT_SKU_SELECTION_CONFIG,
    BacktestConfig,
    SkuSelectionConfig,
)
from reorderly.backtest.dataset import (
    WeeklyBacktestDataset,
    build_weekly_dataset,
    load_weekly_dataset,
)
from reorderly.backtest.metrics import bias, in_sample_naive_mae, mase, wape
from reorderly.backtest.models import (
    ForecastModel,
    MovingAverageBaseline,
    NaiveBaseline,
    SeasonalNaiveBaseline,
    TargetWeek,
)
from reorderly.backtest.runner import (
    BacktestResult,
    default_baseline_models,
    run_backtest,
    run_backtest_from_db,
    save_backtest_csvs,
    save_backtest_sqlite,
    summarize_forecasts,
)
from reorderly.backtest.selection import (
    EligibleSku,
    SelectionSummary,
    SkuSegment,
    select_eligible_skus,
)

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "DEFAULT_BACKTEST_CONFIG",
    "DEFAULT_BACKTEST_ORIGINS",
    "DEFAULT_SKU_SELECTION_CONFIG",
    "EligibleSku",
    "ForecastModel",
    "MovingAverageBaseline",
    "NaiveBaseline",
    "SeasonalNaiveBaseline",
    "SelectionSummary",
    "SkuSegment",
    "SkuSelectionConfig",
    "TargetWeek",
    "WeeklyBacktestDataset",
    "bias",
    "build_weekly_dataset",
    "default_baseline_models",
    "in_sample_naive_mae",
    "load_weekly_dataset",
    "mase",
    "run_backtest",
    "run_backtest_from_db",
    "save_backtest_csvs",
    "save_backtest_sqlite",
    "select_eligible_skus",
    "summarize_forecasts",
    "wape",
]

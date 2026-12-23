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
from reorderly.backtest.features import (
    FEATURE_COLUMNS,
    FEATURE_DESCRIPTIONS,
    build_prediction_frame,
    build_training_frame,
)
from reorderly.backtest.metrics import (
    bias,
    coverage_80,
    in_sample_naive_mae,
    mase,
    wape,
)
from reorderly.backtest.ml import LightGBMQuantileModel
from reorderly.backtest.models import (
    ForecastModel,
    MovingAverageBaseline,
    NaiveBaseline,
    SeasonalNaiveBaseline,
    TargetWeek,
)
from reorderly.backtest.runner import (
    BacktestResult,
    default_all_models,
    default_baseline_models,
    default_ml_models,
    default_statistical_models,
    resolve_models,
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
from reorderly.backtest.statistical import AutoARIMAModel, AutoETSModel

__all__ = [
    "AutoARIMAModel",
    "AutoETSModel",
    "BacktestConfig",
    "BacktestResult",
    "DEFAULT_BACKTEST_CONFIG",
    "DEFAULT_BACKTEST_ORIGINS",
    "DEFAULT_SKU_SELECTION_CONFIG",
    "EligibleSku",
    "FEATURE_COLUMNS",
    "FEATURE_DESCRIPTIONS",
    "ForecastModel",
    "LightGBMQuantileModel",
    "MovingAverageBaseline",
    "NaiveBaseline",
    "SeasonalNaiveBaseline",
    "SelectionSummary",
    "SkuSegment",
    "SkuSelectionConfig",
    "TargetWeek",
    "WeeklyBacktestDataset",
    "bias",
    "build_prediction_frame",
    "build_training_frame",
    "build_weekly_dataset",
    "coverage_80",
    "default_all_models",
    "default_baseline_models",
    "default_ml_models",
    "default_statistical_models",
    "in_sample_naive_mae",
    "load_weekly_dataset",
    "mase",
    "resolve_models",
    "run_backtest",
    "run_backtest_from_db",
    "save_backtest_csvs",
    "save_backtest_sqlite",
    "select_eligible_skus",
    "summarize_forecasts",
    "wape",
]

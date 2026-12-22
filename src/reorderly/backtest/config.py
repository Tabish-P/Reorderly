"""Configuration for rolling-origin weekly backtests and SKU selection.

All defaults are pinned here so experiments are reproducible and every future
model (baselines, statsforecast, LightGBM) runs on identical origins and SKUs.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

# Default 8 non-overlapping 4-week origins across Apr–Oct 2011.
# Together with horizon=4, they evaluate 32 consecutive open weeks from
# 2011-04-25 through 2011-11-28, stopping immediately before the truncated
# final week (2011-12-05, which ends Friday Dec 9 with only 5 calendar days).
DEFAULT_BACKTEST_ORIGINS: tuple[str, ...] = (
    "2011-04-18",
    "2011-05-16",
    "2011-06-13",
    "2011-07-11",
    "2011-08-08",
    "2011-09-05",
    "2011-10-03",
    "2011-10-31",
)


def _validate_iso_monday(date_str: str, field_name: str) -> dt.date:
    """Parse an ISO date string and verify it falls on a Monday."""
    try:
        parsed = dt.date.fromisoformat(date_str)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be an ISO date: {date_str!r}") from exc
    if parsed.weekday() != 0:
        raise ValueError(
            f"{field_name} must be a Monday week_start date, got {date_str!r} "
            f"(weekday={parsed.weekday()})"
        )
    return parsed


@dataclass(frozen=True)
class SkuSelectionConfig:
    """Past-only SKU eligibility and segmentation rules (strictly <= first_origin).

    Evaluating eligibility strictly on history up to the first forecast origin
    prevents survivorship bias (peeking at Year-2 sales to drop dead products).
    """

    min_history_weeks: int = 52
    min_active_weeks: int = 10
    recent_window_weeks: int = 26
    min_recent_active_weeks: int = 1
    steady_min_active_rate: float = 0.70
    moderate_min_active_rate: float = 0.30

    def __post_init__(self) -> None:
        if self.min_history_weeks < 1:
            raise ValueError("min_history_weeks must be at least 1")
        if self.min_active_weeks < 0:
            raise ValueError("min_active_weeks must be non-negative")
        if self.recent_window_weeks < 1:
            raise ValueError("recent_window_weeks must be at least 1")
        if self.min_recent_active_weeks < 0:
            raise ValueError("min_recent_active_weeks must be non-negative")
        if not 0.0 < self.moderate_min_active_rate < self.steady_min_active_rate <= 1.0:
            raise ValueError(
                "Segment thresholds must satisfy "
                "0 < moderate_min_active_rate < steady_min_active_rate <= 1"
            )


@dataclass(frozen=True)
class BacktestConfig:
    """Immutable configuration for a rolling-origin weekly backtest run."""

    db_path: Path = Path("data/reorderly.db")
    forecasts_csv_path: Path = Path("data/backtest_forecasts.csv")
    summary_csv_path: Path = Path("data/backtest_summary.csv")
    write_to_sqlite: bool = False
    horizon: int = 4
    origins: tuple[str, ...] = DEFAULT_BACKTEST_ORIGINS
    exclude_final_partial_week: bool = True
    seed: int = 42
    moving_average_window: int = 4
    seasonal_period_weeks: int = 52
    selection: SkuSelectionConfig = SkuSelectionConfig()

    def __post_init__(self) -> None:
        if self.horizon < 1:
            raise ValueError("horizon must be at least 1")
        if not self.origins:
            raise ValueError("origins must contain at least one forecast origin")
        parsed_origins = [
            _validate_iso_monday(origin, "origins") for origin in self.origins
        ]
        if parsed_origins != sorted(set(parsed_origins)):
            raise ValueError("origins must be strictly ascending unique Monday dates")
        if self.moving_average_window < 1:
            raise ValueError("moving_average_window must be at least 1")
        if self.seasonal_period_weeks < 1:
            raise ValueError("seasonal_period_weeks must be at least 1")

    @property
    def first_origin(self) -> str:
        """Earliest forecast origin in this backtest run."""
        return self.origins[0]


DEFAULT_SKU_SELECTION_CONFIG = SkuSelectionConfig()
DEFAULT_BACKTEST_CONFIG = BacktestConfig()

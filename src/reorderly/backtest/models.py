"""Typed `ForecastModel` protocol and weekly demand baseline models.

Every model receives ONLY history with `week_start <= origin` (never the full
dataset) plus the requested future target weeks with their known calendar
`open_days`. Predictions return `p50` plus optional `p10` and `p90` columns so
probabilistic models in issue #15 (ETS, AutoARIMA, LightGBM quantiles) plug
directly into the same harness without changes.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd
from numpy.typing import NDArray

PREDICTION_COLUMNS: tuple[str, ...] = (
    "stock_code",
    "target_week",
    "horizon",
    "p50",
    "p10",
    "p90",
)


@dataclass(frozen=True)
class TargetWeek:
    """One future week to forecast from a given origin.

    `open_days` is known ahead of time from the store's holiday schedule and is
    not future demand leakage.
    """

    week_start: str
    horizon: int
    open_days: int


@runtime_checkable
class ForecastModel(Protocol):
    """Contract shared by baselines, statistical models, and global ML models."""

    @property
    def name(self) -> str:
        """Stable identifier used in backtest results and leaderboards."""
        ...

    def predict(
        self,
        history: pd.DataFrame,
        origin: str,
        target_weeks: Sequence[TargetWeek],
        seed: int = 42,
    ) -> pd.DataFrame:
        """Predict weekly demand for all SKUs present in `history`.

        `history` contains columns `['stock_code', 'week_start', 'open_days',
        'quantity']` strictly filtered to `week_start <= origin`.
        Returns a DataFrame with columns `PREDICTION_COLUMNS`.
        """
        ...


def _empty_predictions() -> pd.DataFrame:
    return pd.DataFrame(columns=list(PREDICTION_COLUMNS))


def _build_flat_horizon_predictions(
    sku_values: dict[str, float],
    target_weeks: Sequence[TargetWeek],
) -> pd.DataFrame:
    """Repeat each SKU's constant level across open target weeks (`0.0` if closed)."""
    if not sku_values or not target_weeks:
        return _empty_predictions()

    rows: list[tuple[str, str, int, float, float | None, float | None]] = []
    for stock_code in sorted(sku_values):
        level = float(sku_values[stock_code])
        for target in target_weeks:
            pred = level if target.open_days > 0 else 0.0
            rows.append(
                (stock_code, target.week_start, target.horizon, pred, None, None)
            )

    return pd.DataFrame(rows, columns=list(PREDICTION_COLUMNS))


class NaiveBaseline:
    """Predict the last observed open week's demand for every forecast horizon."""

    @property
    def name(self) -> str:
        return "naive"

    def predict(
        self,
        history: pd.DataFrame,
        origin: str,
        target_weeks: Sequence[TargetWeek],
        seed: int = 42,
    ) -> pd.DataFrame:
        _ = (origin, seed)
        if history.empty or not target_weeks:
            return _empty_predictions()

        ordered = history.sort_values(["stock_code", "week_start"], kind="mergesort")
        open_hist = ordered.loc[ordered["open_days"] > 0]
        last_open = (
            open_hist.groupby("stock_code", sort=True)["quantity"].last().to_dict()
        )
        all_skus = sorted(ordered["stock_code"].unique().tolist())
        sku_values = {str(sku): float(last_open.get(sku, 0.0)) for sku in all_skus}
        return _build_flat_horizon_predictions(sku_values, target_weeks)


class MovingAverageBaseline:
    """Predict the arithmetic mean of the last `window` open weeks up to `origin`.

    Closed weeks (`open_days == 0`) are excluded from the rolling window so a
    Christmas shutdown does not artificially drag the demand average down.
    """

    def __init__(self, window: int = 4) -> None:
        if window < 1:
            raise ValueError("window must be at least 1")
        self.window = window

    @property
    def name(self) -> str:
        return "moving_average"

    def predict(
        self,
        history: pd.DataFrame,
        origin: str,
        target_weeks: Sequence[TargetWeek],
        seed: int = 42,
    ) -> pd.DataFrame:
        _ = (origin, seed)
        if history.empty or not target_weeks:
            return _empty_predictions()

        ordered = history.sort_values(["stock_code", "week_start"], kind="mergesort")
        open_hist = ordered.loc[ordered["open_days"] > 0]
        trailing = open_hist.groupby("stock_code", sort=True).tail(self.window)
        means = trailing.groupby("stock_code", sort=True)["quantity"].mean().to_dict()

        all_skus = sorted(ordered["stock_code"].unique().tolist())
        sku_values = {str(sku): float(means.get(sku, 0.0)) for sku in all_skus}
        return _build_flat_horizon_predictions(sku_values, target_weeks)


class SeasonalNaiveBaseline:
    """Predict demand from the same calendar week `season_length` weeks earlier.

    Uses exact calendar arithmetic (`target_week - season_length * 7 days`) so
    closed Christmas weeks never shift the seasonal alignment. If the lagged
    calendar week was closed (`open_days == 0`) or precedes a SKU's history,
    falls back deterministically to the nearest earlier open week (or the SKU's
    last open week up to `origin` if no earlier open week exists).
    """

    def __init__(self, season_length: int = 52) -> None:
        if season_length < 1:
            raise ValueError("season_length must be at least 1")
        self.season_length = season_length

    @property
    def name(self) -> str:
        return "seasonal_naive"

    def predict(
        self,
        history: pd.DataFrame,
        origin: str,
        target_weeks: Sequence[TargetWeek],
        seed: int = 42,
    ) -> pd.DataFrame:
        _ = (origin, seed)
        if history.empty or not target_weeks:
            return _empty_predictions()

        ordered = history.sort_values(["stock_code", "week_start"], kind="mergesort")
        open_hist = ordered.loc[ordered["open_days"] > 0]

        # Pre-index each SKU's open-week dates and quantities for O(log N) lookup.
        sku_open_dates: dict[str, list[str]] = {}
        sku_open_qtys: dict[str, NDArray[np.float64]] = {}
        sku_open_lookup: dict[str, dict[str, float]] = {}
        for sku_key, group in open_hist.groupby("stock_code", sort=True):
            sku = str(sku_key)
            dates = group["week_start"].astype(str).tolist()
            qtys = group["quantity"].to_numpy(dtype=float)
            sku_open_dates[sku] = dates
            sku_open_qtys[sku] = qtys
            sku_open_lookup[sku] = dict(zip(dates, qtys.tolist(), strict=True))

        lag_targets = [
            (
                target,
                (
                    dt.date.fromisoformat(target.week_start)
                    - dt.timedelta(weeks=self.season_length)
                ).isoformat(),
            )
            for target in target_weeks
        ]

        all_skus = sorted(ordered["stock_code"].astype(str).unique().tolist())
        rows: list[tuple[str, str, int, float, float | None, float | None]] = []

        for sku in all_skus:
            lookup = sku_open_lookup.get(sku)
            sku_dates = sku_open_dates.get(sku)
            sku_qtys = sku_open_qtys.get(sku)
            for target, lag_week in lag_targets:
                if (
                    target.open_days == 0
                    or not lookup
                    or not sku_dates
                    or sku_qtys is None
                ):
                    pred = 0.0
                elif lag_week in lookup:
                    pred = float(lookup[lag_week])
                else:
                    # Nearest earlier open week <= lag_week; fallback to last open week.
                    insert_idx = (
                        int(np.searchsorted(sku_dates, lag_week, side="right")) - 1
                    )
                    pred = (
                        float(sku_qtys[insert_idx])
                        if insert_idx >= 0
                        else float(sku_qtys[-1])
                    )
                rows.append((sku, target.week_start, target.horizon, pred, None, None))

        return pd.DataFrame(rows, columns=list(PREDICTION_COLUMNS))

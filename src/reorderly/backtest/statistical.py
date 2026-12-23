"""Local statistical weekly demand models powered by `statsforecast`.

Both `AutoETSModel` and `AutoARIMAModel` conform to `ForecastModel`, receive
strictly past-only history (`week_start <= origin`), and emit 80% central
prediction intervals mapped to `p10` (`lo-80`), `p50` (point), and `p90` (`hi-80`).

Design notes:
- Uses `season_length=1` because each SKU has 52–101 weeks of history across the
  8 backtest origins (< 2 full 52-week cycles), and `AutoETS` caps seasonal
  periods at 24. Annual seasonality is captured globally by LightGBM.
- Closed store weeks (`open_days == 0`, e.g. Christmas shutdowns) are linearly
  interpolated inside the regular Monday grid before fitting so artificial zero
  drops do not distort residual variance or prediction intervals. Any future
  closed target week is still forced to `0.0`.
- Raw predictions are returned before non-negativity/monotonicity post-processing
  so the backtest runner can report exact `quantile_fixups` uniformly across all
  models.
"""

from __future__ import annotations

import datetime as dt
import os
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from reorderly.backtest.models import (
    PREDICTION_COLUMNS,
    TargetWeek,
    _empty_predictions,
)

# Standard normal 90th percentile for fallback symmetric 80% prediction intervals.
_Z_80 = 1.2815515655446004
_MULTIPROCESSING_MIN_SKUS = 64


def _prepare_regular_series_and_fallbacks(
    history: pd.DataFrame,
    origin: str,
) -> tuple[pd.DataFrame, dict[str, tuple[float, float]], list[str]]:
    """Build a gap-free `W-MON` StatsForecast frame up to `origin` + fallbacks.

    Closed weeks (`open_days == 0`) are linearly interpolated along each SKU's
    series so holiday closures do not create spurious zero-demand shocks.
    """
    filtered = history.loc[
        history["week_start"].astype(str) <= origin,
        ["stock_code", "week_start", "open_days", "quantity"],
    ].copy()
    if filtered.empty:
        return (
            pd.DataFrame(columns=["unique_id", "ds", "y"]),
            {},
            [],
        )

    filtered["stock_code"] = filtered["stock_code"].astype(str)
    filtered["week_start"] = filtered["week_start"].astype(str)
    filtered["open_days"] = filtered["open_days"].astype(int)
    filtered["quantity"] = filtered["quantity"].astype(float)
    filtered = filtered.sort_values(
        ["stock_code", "week_start"], kind="mergesort"
    ).drop_duplicates(subset=["stock_code", "week_start"], keep="last")

    all_skus = sorted(filtered["stock_code"].unique().tolist())

    # Compute deterministic trailing-4-open-week fallback stats per SKU.
    open_hist = filtered.loc[filtered["open_days"] > 0]
    fallbacks: dict[str, tuple[float, float]] = {}
    for sku_key, grp in open_hist.groupby("stock_code", sort=True):
        vals = grp["quantity"].to_numpy(dtype=np.float64)
        tail = vals[-4:]
        mean_val = float(np.mean(tail))
        std_val = float(np.std(tail, ddof=0)) if tail.size >= 2 else 0.0
        fallbacks[str(sku_key)] = (mean_val, std_val)
    for sku in all_skus:
        fallbacks.setdefault(sku, (0.0, 0.0))

    # Build consecutive Monday grid from each SKU's first observed week to `origin`.
    origin_date = dt.date.fromisoformat(origin)
    min_date = dt.date.fromisoformat(str(filtered["week_start"].min()))
    all_mondays: list[str] = []
    curr = min_date
    while curr <= origin_date:
        all_mondays.append(curr.isoformat())
        curr += dt.timedelta(days=7)
    week_to_pos = {w: i for i, w in enumerate(all_mondays)}
    end_pos = len(all_mondays) - 1

    first_weeks = filtered.groupby("stock_code", sort=True)["week_start"].min()
    sku_col: list[str] = []
    week_col: list[str] = []
    for first_sku, first_w in zip(
        first_weeks.index.astype(str).tolist(),
        first_weeks.astype(str).tolist(),
        strict=True,
    ):
        start_pos = week_to_pos[first_w]
        span = end_pos - start_pos + 1
        sku_col.extend([first_sku] * span)
        week_col.extend(all_mondays[start_pos : end_pos + 1])

    skeleton = pd.DataFrame({"stock_code": sku_col, "week_start": week_col})
    grid = skeleton.merge(filtered, on=["stock_code", "week_start"], how="left")
    grid["open_days"] = grid["open_days"].fillna(0).astype(int)
    grid["quantity"] = grid["quantity"].fillna(0.0).astype(float)

    # Mask closed weeks to NaN and linearly interpolate within each SKU.
    grid["y"] = np.where(
        grid["open_days"].to_numpy(dtype=np.int64) > 0,
        grid["quantity"].to_numpy(dtype=np.float64),
        np.nan,
    )
    grid["y"] = (
        grid.groupby("stock_code", sort=False)["y"]
        .transform(lambda s: s.interpolate(method="linear").ffill().bfill())
        .fillna(0.0)
    )

    sf_df = pd.DataFrame(
        {
            "unique_id": grid["stock_code"].astype(str),
            "ds": pd.to_datetime(grid["week_start"], format="%Y-%m-%d"),
            "y": grid["y"].astype(np.float64),
        }
    )
    return sf_df, fallbacks, all_skus


def _forecast_with_statsforecast(
    *,
    sf_model: Any,
    model_col: str,
    history: pd.DataFrame,
    origin: str,
    target_weeks: Sequence[TargetWeek],
    n_jobs: int,
) -> pd.DataFrame:
    """Run one StatsForecast model with 80% intervals and deterministic fallbacks."""
    if history.empty or not target_weeks:
        return _empty_predictions()

    sf_df, fallbacks, all_skus = _prepare_regular_series_and_fallbacks(
        history, origin=origin
    )
    if not all_skus:
        return _empty_predictions()

    # Route ultra-short series (< 3 observations) straight to deterministic fallback.
    series_lengths = sf_df.groupby("unique_id", sort=False).size()
    fit_skus = set(series_lengths.loc[series_lengths >= 3].index.astype(str).tolist())
    max_horizon = max(t.horizon for t in target_weeks)

    sf_lookup: dict[tuple[str, str], tuple[float, float, float]] = {}
    if fit_skus:
        from statsforecast import StatsForecast

        fit_df = sf_df.loc[sf_df["unique_id"].isin(fit_skus)].reset_index(drop=True)
        effective_jobs = 1 if len(fit_skus) < _MULTIPROCESSING_MIN_SKUS else n_jobs
        sf = StatsForecast(
            models=[sf_model],
            freq="W-MON",
            n_jobs=effective_jobs,
        )
        prev_pywarnings = os.environ.get("PYTHONWARNINGS")
        worker_filter = "ignore:possible convergence problem:UserWarning"
        os.environ["PYTHONWARNINGS"] = (
            f"{prev_pywarnings},{worker_filter}" if prev_pywarnings else worker_filter
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                warnings.simplefilter("ignore", RuntimeWarning)
                fc = sf.forecast(df=fit_df, h=max_horizon, level=[80])
        finally:
            if prev_pywarnings is None:
                os.environ.pop("PYTHONWARNINGS", None)
            else:
                os.environ["PYTHONWARNINGS"] = prev_pywarnings

        lo_col = f"{model_col}-lo-80"
        hi_col = f"{model_col}-hi-80"
        ds_strs = pd.to_datetime(fc["ds"]).dt.strftime("%Y-%m-%d").tolist()
        for uid, ds_str, p50_val, p10_val, p90_val in zip(
            fc["unique_id"].astype(str).tolist(),
            ds_strs,
            fc[model_col].to_numpy(dtype=np.float64).tolist(),
            fc[lo_col].to_numpy(dtype=np.float64).tolist(),
            fc[hi_col].to_numpy(dtype=np.float64).tolist(),
            strict=True,
        ):
            if np.isfinite(p50_val) and np.isfinite(p10_val) and np.isfinite(p90_val):
                sf_lookup[(uid, ds_str)] = (
                    float(p50_val),
                    float(p10_val),
                    float(p90_val),
                )

    rows: list[tuple[str, str, int, float, float, float]] = []
    for sku in all_skus:
        fb_mean, fb_std = fallbacks[sku]
        for target in target_weeks:
            if target.open_days == 0:
                rows.append((sku, target.week_start, target.horizon, 0.0, 0.0, 0.0))
                continue
            pred_triple = sf_lookup.get((sku, target.week_start))
            if pred_triple is not None:
                p50_v, p10_v, p90_v = pred_triple
            else:
                p50_v = fb_mean
                p10_v = fb_mean - _Z_80 * fb_std
                p90_v = fb_mean + _Z_80 * fb_std
            rows.append((sku, target.week_start, target.horizon, p50_v, p10_v, p90_v))

    return pd.DataFrame(rows, columns=list(PREDICTION_COLUMNS))


class AutoETSModel:
    """Per-SKU Automatic Error-Trend-Seasonality model with 80% intervals."""

    def __init__(self, *, season_length: int = 1, n_jobs: int = -1) -> None:
        if season_length < 1:
            raise ValueError("season_length must be at least 1")
        self.season_length = season_length
        self.n_jobs = n_jobs

    @property
    def name(self) -> str:
        return "auto_ets"

    def predict(
        self,
        history: pd.DataFrame,
        origin: str,
        target_weeks: Sequence[TargetWeek],
        seed: int = 42,
    ) -> pd.DataFrame:
        _ = seed
        from statsforecast.models import AutoETS

        model = AutoETS(season_length=self.season_length, alias="AutoETS")
        return _forecast_with_statsforecast(
            sf_model=model,
            model_col="AutoETS",
            history=history,
            origin=origin,
            target_weeks=target_weeks,
            n_jobs=self.n_jobs,
        )


class AutoARIMAModel:
    """Per-SKU stepwise Automatic ARIMA model with 80% prediction intervals."""

    def __init__(
        self,
        *,
        season_length: int = 1,
        max_p: int = 3,
        max_q: int = 3,
        max_d: int = 1,
        stepwise: bool = True,
        approximation: bool = True,
        n_jobs: int = -1,
    ) -> None:
        if season_length < 1:
            raise ValueError("season_length must be at least 1")
        if max_p < 0 or max_q < 0 or max_d < 0:
            raise ValueError("max_p, max_q, and max_d must be non-negative")
        self.season_length = season_length
        self.max_p = max_p
        self.max_q = max_q
        self.max_d = max_d
        self.stepwise = stepwise
        self.approximation = approximation
        self.n_jobs = n_jobs

    @property
    def name(self) -> str:
        return "auto_arima"

    def predict(
        self,
        history: pd.DataFrame,
        origin: str,
        target_weeks: Sequence[TargetWeek],
        seed: int = 42,
    ) -> pd.DataFrame:
        _ = seed
        from statsforecast.models import AutoARIMA

        model = AutoARIMA(
            season_length=self.season_length,
            max_p=self.max_p,
            max_q=self.max_q,
            max_d=self.max_d,
            stepwise=self.stepwise,
            approximation=self.approximation,
            alias="AutoARIMA",
        )
        return _forecast_with_statsforecast(
            sf_model=model,
            model_col="AutoARIMA",
            history=history,
            origin=origin,
            target_weeks=target_weeks,
            n_jobs=self.n_jobs,
        )

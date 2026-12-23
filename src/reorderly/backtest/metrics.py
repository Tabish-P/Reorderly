"""Retail demand forecast accuracy metrics: WAPE, MASE, bias, and 80% coverage.

Conventions:
- WAPE = sum(|y - yhat|) / sum(|y|). Returns NaN when sum(|y|) == 0 or empty.
- MASE = mean(|y - yhat|) / scale, where `scale` is the in-sample one-step
  naive MAE computed STRICTLY on open-week training history with
  `week_start <= origin`. Returns NaN when `scale == 0`, `scale` is NaN, or
  the evaluation slice is empty.
- bias = sum(yhat - y) / sum(|y|). Positive means over-forecasting (excess
  stock risk); negative means under-forecasting (stockout risk). Returns NaN
  when sum(|y|) == 0 or empty.
- coverage_80 = fraction of finite-interval rows with `p10 <= y <= p90`.
  Returns NaN when no rows have finite `(p10, p90)` intervals (e.g. point-only
  baselines) or when empty.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _to_1d_float_array(values: ArrayLike, name: str) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got shape {arr.shape}")
    return arr


def _validate_pair(
    actuals: ArrayLike,
    predictions: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    y = _to_1d_float_array(actuals, "actuals")
    yhat = _to_1d_float_array(predictions, "predictions")
    if y.shape[0] != yhat.shape[0]:
        raise ValueError(
            f"actuals and predictions must have equal length "
            f"({y.shape[0]} != {yhat.shape[0]})"
        )
    return y, yhat


def wape(actuals: ArrayLike, predictions: ArrayLike) -> float:
    """Weighted Absolute Percentage Error: sum(|y - yhat|) / sum(|y|)."""
    y, yhat = _validate_pair(actuals, predictions)
    if y.size == 0:
        return math.nan
    denom = float(np.sum(np.abs(y)))
    if denom == 0.0:
        return math.nan
    return float(np.sum(np.abs(y - yhat))) / denom


def bias(actuals: ArrayLike, predictions: ArrayLike) -> float:
    """Relative signed forecast bias: sum(yhat - y) / sum(|y|).

    Positive = over-forecast (predicted > actual).
    Negative = under-forecast (predicted < actual).
    """
    y, yhat = _validate_pair(actuals, predictions)
    if y.size == 0:
        return math.nan
    denom = float(np.sum(np.abs(y)))
    if denom == 0.0:
        return math.nan
    return float(np.sum(yhat - y)) / denom


def in_sample_naive_mae(history_open_quantities: Sequence[float] | ArrayLike) -> float:
    """Compute one-step naive MAE strictly over chronological training history.

    Callers MUST pass only open-week demand with `week_start <= origin`.
    Returns NaN if fewer than 2 training observations exist.
    """
    hist = _to_1d_float_array(history_open_quantities, "history_open_quantities")
    if hist.size < 2:
        return math.nan
    diffs = np.abs(np.diff(hist))
    return float(np.mean(diffs))


def mase(actuals: ArrayLike, predictions: ArrayLike, scale: float) -> float:
    """Mean Absolute Scaled Error: mean(|y - yhat|) / in_sample_naive_mae.

    Returns NaN when `actuals` is empty or `scale` is NaN or non-positive
    (e.g. a constant training series with zero step-to-step change).
    """
    y, yhat = _validate_pair(actuals, predictions)
    if y.size == 0 or math.isnan(scale) or scale <= 0.0:
        return math.nan
    mae = float(np.mean(np.abs(y - yhat)))
    return mae / scale


def coverage_80(
    actuals: ArrayLike,
    p10: ArrayLike,
    p90: ArrayLike,
) -> float:
    """Empirical 80% prediction interval coverage: mean(p10 <= actual <= p90).

    Rows with NaN `p10` or `p90` are ignored; returns NaN if empty or if no
    valid prediction intervals are present (such as point-only baselines).
    """
    y = _to_1d_float_array(actuals, "actuals")
    lo = _to_1d_float_array(p10, "p10")
    hi = _to_1d_float_array(p90, "p90")
    if not (y.shape[0] == lo.shape[0] == hi.shape[0]):
        raise ValueError(
            "actuals, p10, and p90 must have equal length "
            f"({y.shape[0]}, {lo.shape[0]}, {hi.shape[0]})"
        )
    if y.size == 0:
        return math.nan
    valid = (~np.isnan(y)) & (~np.isnan(lo)) & (~np.isnan(hi))
    if not np.any(valid):
        return math.nan
    covered = (y[valid] >= lo[valid]) & (y[valid] <= hi[valid])
    return float(np.mean(covered))

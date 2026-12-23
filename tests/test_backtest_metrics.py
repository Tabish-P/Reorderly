"""Hand-computed unit tests for WAPE, MASE, and relative bias metrics."""

from __future__ import annotations

import math

import pytest

from reorderly.backtest.metrics import (
    bias,
    coverage_80,
    in_sample_naive_mae,
    mase,
    wape,
)


def test_wape_hand_computed_including_zero_actual_weeks() -> None:
    # Actuals contain a zero week (where MAPE would divide by zero).
    # |10-12| + |0-2| + |20-16| + |10-10| = 2 + 2 + 4 + 0 = 8
    # sum(|actuals|) = 10 + 0 + 20 + 10 = 40  -> WAPE = 8 / 40 = 0.20
    actuals = [10.0, 0.0, 20.0, 10.0]
    preds = [12.0, 2.0, 16.0, 10.0]
    assert wape(actuals, preds) == pytest.approx(0.20)


def test_bias_sign_conventions_over_under_and_balanced() -> None:
    # Over-forecast: sum(yhat - y) = (15-10) + (25-20) = +10, sum(y) = 30 -> +1/3
    assert bias([10.0, 20.0], [15.0, 25.0]) == pytest.approx(10.0 / 30.0)

    # Under-forecast: sum(yhat - y) = (8-10) + (12-20) = -10, sum(y) = 30 -> -1/3
    assert bias([10.0, 20.0], [8.0, 12.0]) == pytest.approx(-10.0 / 30.0)

    # Balanced errors cancel to 0.0 bias even though WAPE > 0
    assert bias([10.0, 20.0], [15.0, 15.0]) == pytest.approx(0.0)
    assert wape([10.0, 20.0], [15.0, 15.0]) == pytest.approx(10.0 / 30.0)


def test_mase_hand_computed_strictly_on_training_history() -> None:
    # Training history <= origin: [10, 14, 12, 18]
    # In-sample one-step diffs: |14-10|=4, |12-14|=2, |18-12|=6 -> scale = 12/3 = 4.0
    train_history = [10.0, 14.0, 12.0, 18.0]
    scale = in_sample_naive_mae(train_history)
    assert scale == pytest.approx(4.0)

    # Forecast errors over 2-week horizon: |20-18|=2, |22-16|=6 -> MAE = 4.0
    # MASE = 4.0 / 4.0 = 1.0 (matches one-step naive benchmark)
    assert mase([20.0, 22.0], [18.0, 16.0], scale=scale) == pytest.approx(1.0)

    # Better model: MAE = 2.0 -> MASE = 0.5 (< 1 beats naive)
    assert mase([20.0, 22.0], [18.0, 20.0], scale=scale) == pytest.approx(0.5)


def test_metric_edge_cases_return_nan_cleanly() -> None:
    # Empty arrays
    assert math.isnan(wape([], []))
    assert math.isnan(bias([], []))
    assert math.isnan(mase([], [], scale=2.0))

    # Zero actuals denominator
    assert math.isnan(wape([0.0, 0.0], [1.0, 2.0]))
    assert math.isnan(bias([0.0, 0.0], [1.0, 2.0]))

    # Constant training series -> in-sample naive MAE == 0 -> MASE is NaN
    zero_scale = in_sample_naive_mae([5.0, 5.0, 5.0, 5.0])
    assert zero_scale == pytest.approx(0.0)
    assert math.isnan(mase([5.0, 6.0], [5.0, 5.0], scale=zero_scale))

    # Fewer than 2 training observations -> NaN scale -> NaN MASE
    short_scale = in_sample_naive_mae([10.0])
    assert math.isnan(short_scale)
    assert math.isnan(mase([10.0], [10.0], scale=short_scale))


def test_metrics_reject_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="equal length"):
        wape([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="equal length"):
        bias([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="equal length"):
        mase([1.0, 2.0], [1.0], scale=1.0)
    with pytest.raises(ValueError, match="equal length"):
        coverage_80([1.0, 2.0], [0.0], [2.0, 3.0])


def test_coverage_80_hand_computed_and_nan_baselines() -> None:
    # 4 rows: 3 covered (including exact lower & upper bounds), 1 outside -> 0.75
    actuals = [0.0, 10.0, 20.0, 25.0]
    p10 = [0.0, 5.0, 10.0, 10.0]
    p90 = [5.0, 15.0, 20.0, 20.0]
    assert coverage_80(actuals, p10, p90) == pytest.approx(0.75)

    # Point-only baselines (all NaN p10/p90) return NaN cleanly
    assert math.isnan(
        coverage_80([10.0, 20.0], [math.nan, math.nan], [math.nan, math.nan])
    )
    assert math.isnan(coverage_80([], [], []))

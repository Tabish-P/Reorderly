"""Global direct multi-horizon LightGBM quantile model (P10 / P50 / P90).

Trains three deterministic LightGBM quantile boosters (`alpha = 0.10, 0.50, 0.90`)
pooled across all eligible SKUs at each forecast origin using strictly past-only
features from `reorderly.backtest.features`.

Raw predictions are returned prior to non-negativity/monotonicity post-processing
so the backtest runner applies uniform clipping/clamping and reports exact
`quantile_fixups` across all models.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np
import pandas as pd

from reorderly.backtest.features import (
    FEATURE_COLUMNS,
    build_prediction_frame,
    build_training_frame,
)
from reorderly.backtest.models import (
    PREDICTION_COLUMNS,
    TargetWeek,
    _empty_predictions,
)

_QUANTILE_LEVELS: tuple[tuple[str, float], ...] = (
    ("p10", 0.10),
    ("p50", 0.50),
    ("p90", 0.90),
)


class LightGBMQuantileModel:
    """Direct multi-horizon global LightGBM model producing P10, P50, and P90."""

    def __init__(
        self,
        *,
        n_estimators: int = 300,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        min_child_samples: int = 50,
        subsample: float = 0.8,
        subsample_freq: int = 1,
        colsample_bytree: float = 0.8,
        min_history_weeks: int = 4,
        n_jobs: int | None = None,
    ) -> None:
        if n_estimators < 1:
            raise ValueError("n_estimators must be at least 1")
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if num_leaves < 2:
            raise ValueError("num_leaves must be at least 2")
        if min_child_samples < 1:
            raise ValueError("min_child_samples must be at least 1")
        if min_history_weeks < 1:
            raise ValueError("min_history_weeks must be at least 1")
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.subsample_freq = subsample_freq
        self.colsample_bytree = colsample_bytree
        self.min_history_weeks = min_history_weeks
        self.n_jobs = n_jobs

    @property
    def name(self) -> str:
        return "lightgbm"

    def predict(
        self,
        history: pd.DataFrame,
        origin: str,
        target_weeks: Sequence[TargetWeek],
        seed: int = 42,
    ) -> pd.DataFrame:
        if history.empty or not target_weeks:
            return _empty_predictions()

        horizons = tuple(sorted({int(t.horizon) for t in target_weeks}))
        pred_frame = build_prediction_frame(
            history,
            origin=origin,
            target_weeks=target_weeks,
        )
        if pred_frame.empty:
            return _empty_predictions()

        train_frame = build_training_frame(
            history,
            origin=origin,
            horizons=horizons,
            min_history_weeks=self.min_history_weeks,
        )

        # Fallback if history is too short to produce enough supervised rows.
        if len(train_frame) < 2:
            fallback = pred_frame["sku_hist_mean"].fillna(0.0).to_numpy(dtype=float)
            closed_mask = (
                pred_frame["target_open_days"].to_numpy(dtype=np.float64) <= 0.0
            )
            fallback = np.where(closed_mask, 0.0, fallback)
            return pd.DataFrame(
                {
                    "stock_code": pred_frame["stock_code"].astype(str),
                    "target_week": pred_frame["target_week"].astype(str),
                    "horizon": pred_frame["horizon"].astype(int),
                    "p50": fallback,
                    "p10": fallback,
                    "p90": fallback,
                },
                columns=list(PREDICTION_COLUMNS),
            )

        import lightgbm as lgb

        feature_list = list(FEATURE_COLUMNS)
        x_train = train_frame[feature_list].to_numpy(dtype=np.float64)
        y_train = train_frame["target"].to_numpy(dtype=np.float64)
        x_pred = pred_frame[feature_list].to_numpy(dtype=np.float64)

        n_train = len(train_frame)
        effective_min_child = max(1, min(self.min_child_samples, n_train // 4))
        if self.n_jobs is not None:
            num_threads = self.n_jobs
        elif n_train < 5_000:
            num_threads = 1
        else:
            num_threads = os.cpu_count() or 1

        quantile_preds: dict[str, np.ndarray[tuple[int], np.dtype[np.float64]]] = {}
        for col_name, alpha in _QUANTILE_LEVELS:
            dataset = lgb.Dataset(
                x_train,
                label=y_train,
                feature_name=feature_list,
            )
            params: dict[str, object] = {
                "objective": "quantile",
                "alpha": alpha,
                "learning_rate": self.learning_rate,
                "num_leaves": self.num_leaves,
                "min_child_samples": effective_min_child,
                "bagging_fraction": self.subsample,
                "bagging_freq": self.subsample_freq,
                "feature_fraction": self.colsample_bytree,
                "seed": seed,
                "bagging_seed": seed,
                "feature_fraction_seed": seed,
                "data_random_seed": seed,
                "deterministic": True,
                "force_col_wise": True,
                "num_threads": num_threads,
                "verbosity": -1,
            }
            booster = lgb.train(
                params=params,
                train_set=dataset,
                num_boost_round=self.n_estimators,
            )
            preds = np.asarray(booster.predict(x_pred), dtype=np.float64)
            quantile_preds[col_name] = preds

        closed_mask = pred_frame["target_open_days"].to_numpy(dtype=np.float64) <= 0.0
        p50 = np.where(closed_mask, 0.0, quantile_preds["p50"])
        p10 = np.where(closed_mask, 0.0, quantile_preds["p10"])
        p90 = np.where(closed_mask, 0.0, quantile_preds["p90"])

        return pd.DataFrame(
            {
                "stock_code": pred_frame["stock_code"].astype(str),
                "target_week": pred_frame["target_week"].astype(str),
                "horizon": pred_frame["horizon"].astype(int),
                "p50": p50,
                "p10": p10,
                "p90": p90,
            },
            columns=list(PREDICTION_COLUMNS),
        )

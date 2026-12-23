"""Leakage-proof feature engineering for global weekly demand ML models.

Every feature in `FEATURE_COLUMNS` is derived strictly from observations with
`week_start <= cutoff_week` (and `cutoff_week <= origin`), plus known future
calendar attributes of `target_week` (`horizon`, `target_open_days`,
`week_of_year_sin`, `week_of_year_cos`, `target_month`).

Closed store weeks (`open_days == 0`, e.g. Christmas shutdowns) are masked to
`NaN` before computing open-week lags, rolling windows, and expanding SKU
statistics so holiday closures never artificially pull demand averages down or
shift 52-week calendar alignments.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from reorderly.backtest.config import DEFAULT_SKU_SELECTION_CONFIG, SkuSelectionConfig
from reorderly.backtest.models import TargetWeek

RECENT_LAG_STEPS: tuple[tuple[str, int], ...] = (
    ("lag_1", 0),
    ("lag_2", 1),
    ("lag_4", 3),
    ("lag_8", 7),
    ("lag_13", 12),
)

ROLLING_WINDOWS: tuple[int, ...] = (4, 8, 13, 26)

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "horizon": "Forecast horizon in weeks ahead of cutoff (1..H).",
    "lag_1": "Open-week demand at cutoff week (t - 0w, immediately prior to h=1).",
    "lag_2": "Open-week demand 1 calendar week before cutoff (t - 1w).",
    "lag_4": "Open-week demand 3 calendar weeks before cutoff (t - 3w).",
    "lag_8": "Open-week demand 7 calendar weeks before cutoff (t - 7w).",
    "lag_13": "Open-week demand 12 calendar weeks before cutoff (t - 12w).",
    "lag_52": (
        "Open-week demand 52 calendar weeks before target_week (target_week - 52w), "
        "strictly constrained to <= cutoff_week."
    ),
    "rolling_mean_4w": (
        "Mean open-week demand over trailing 4 calendar weeks <= cutoff."
    ),
    "rolling_std_4w": (
        "Population std of open-week demand over trailing 4 calendar weeks <= cutoff."
    ),
    "rolling_nonzero_rate_4w": (
        "Fraction of open weeks with quantity > 0 over trailing 4 weeks <= cutoff."
    ),
    "rolling_mean_8w": (
        "Mean open-week demand over trailing 8 calendar weeks <= cutoff."
    ),
    "rolling_std_8w": (
        "Population std of open-week demand over trailing 8 calendar weeks <= cutoff."
    ),
    "rolling_nonzero_rate_8w": (
        "Fraction of open weeks with quantity > 0 over trailing 8 weeks <= cutoff."
    ),
    "rolling_mean_13w": (
        "Mean open-week demand over trailing 13 calendar weeks <= cutoff."
    ),
    "rolling_std_13w": (
        "Population std of open-week demand over trailing 13 calendar weeks <= cutoff."
    ),
    "rolling_nonzero_rate_13w": (
        "Fraction of open weeks with quantity > 0 over trailing 13 weeks <= cutoff."
    ),
    "rolling_mean_26w": (
        "Mean open-week demand over trailing 26 calendar weeks <= cutoff."
    ),
    "rolling_std_26w": (
        "Population std of open-week demand over trailing 26 calendar weeks <= cutoff."
    ),
    "rolling_nonzero_rate_26w": (
        "Fraction of open weeks with quantity > 0 over trailing 26 weeks <= cutoff."
    ),
    "target_open_days": "Known scheduled open days in target_week (0..7).",
    "week_of_year_sin": "Cyclical sine encoding of target_week ISO week of year.",
    "week_of_year_cos": "Cyclical cosine encoding of target_week ISO week of year.",
    "target_month": "Calendar month (1..12) of target_week Monday.",
    "sku_hist_mean": "Expanding open-week mean demand for this SKU strictly <= cutoff.",
    "sku_hist_std": (
        "Expanding open-week population std demand for this SKU strictly <= cutoff."
    ),
    "sku_hist_active_rate": (
        "Expanding fraction of open weeks with quantity > 0 strictly <= cutoff."
    ),
    "sku_hist_weeks": (
        "SKU tenure in calendar weeks from first observed week through cutoff."
    ),
    "sku_weeks_since_last_sale": (
        "Calendar weeks elapsed since the SKU's most recent open-week sale <= cutoff."
    ),
    "sku_segment_code": (
        "Past-only intermittency segment code at cutoff "
        "(0=intermittent, 1=moderate, 2=steady)."
    ),
}

FEATURE_COLUMNS: tuple[str, ...] = tuple(FEATURE_DESCRIPTIONS.keys())

TRAINING_META_COLUMNS: tuple[str, ...] = (
    "stock_code",
    "cutoff_week",
    "target_week",
    "target",
)

PREDICTION_META_COLUMNS: tuple[str, ...] = (
    "stock_code",
    "cutoff_week",
    "target_week",
)


def _calendar_features_for_weeks(weeks: Sequence[str]) -> pd.DataFrame:
    """Compute known cyclical calendar features for unique ISO Monday strings."""
    unique_weeks = sorted(set(weeks))
    rows: list[tuple[str, float, float, int]] = []
    for week_str in unique_weeks:
        parsed = dt.date.fromisoformat(week_str)
        iso_week = parsed.isocalendar().week
        angle = 2.0 * math.pi * (iso_week / 52.0)
        rows.append(
            (
                week_str,
                math.sin(angle),
                math.cos(angle),
                parsed.month,
            )
        )
    return pd.DataFrame(
        rows,
        columns=["target_week", "week_of_year_sin", "week_of_year_cos", "target_month"],
    )


def _normalize_history_grid(history: pd.DataFrame, origin: str) -> pd.DataFrame:
    """Filter strictly to `week_start <= origin` on a gap-free per-SKU Monday grid."""
    if history.empty:
        return pd.DataFrame(
            columns=["stock_code", "week_start", "open_days", "quantity"]
        )

    # Strict temporal barrier on line 1: drop any row after `origin`.
    filtered = history.loc[
        history["week_start"].astype(str) <= origin,
        ["stock_code", "week_start", "open_days", "quantity"],
    ].copy()
    if filtered.empty:
        return pd.DataFrame(
            columns=["stock_code", "week_start", "open_days", "quantity"]
        )

    filtered["stock_code"] = filtered["stock_code"].astype(str)
    filtered["week_start"] = filtered["week_start"].astype(str)
    filtered["open_days"] = filtered["open_days"].astype(int)
    filtered["quantity"] = filtered["quantity"].astype(float)
    filtered = filtered.sort_values(
        ["stock_code", "week_start"], kind="mergesort"
    ).drop_duplicates(subset=["stock_code", "week_start"], keep="last")

    # Check if already on a consecutive 7-day grid per SKU (fast path for dataset.py).
    unique_weeks = filtered["week_start"].unique().tolist()
    week_ordinals = {
        str(w): dt.date.fromisoformat(str(w)).toordinal() for w in unique_weeks
    }
    ordinals = filtered["week_start"].map(week_ordinals)
    day_diffs = ordinals.groupby(filtered["stock_code"], sort=False).diff().dropna()
    is_contiguous = bool((day_diffs == 7).all())

    if is_contiguous:
        return filtered.reset_index(drop=True)

    # Reindex sparse/gapped inputs onto consecutive Mondays up to each SKU's last week.
    min_date = dt.date.fromisoformat(str(filtered["week_start"].min()))
    max_date = dt.date.fromisoformat(str(filtered["week_start"].max()))
    all_mondays: list[str] = []
    curr = min_date
    while curr <= max_date:
        all_mondays.append(curr.isoformat())
        curr += dt.timedelta(days=7)
    week_to_pos = {w: i for i, w in enumerate(all_mondays)}

    bounds = filtered.groupby("stock_code", sort=True)["week_start"].agg(["min", "max"])
    sku_col: list[str] = []
    week_col: list[str] = []
    for sku_key, row in bounds.iterrows():
        start_pos = week_to_pos[str(row["min"])]
        end_pos = week_to_pos[str(row["max"])]
        span = end_pos - start_pos + 1
        sku_col.extend([str(sku_key)] * span)
        week_col.extend(all_mondays[start_pos : end_pos + 1])

    skeleton = pd.DataFrame({"stock_code": sku_col, "week_start": week_col})
    reindexed = skeleton.merge(filtered, on=["stock_code", "week_start"], how="left")
    reindexed["open_days"] = reindexed["open_days"].fillna(0).astype(int)
    reindexed["quantity"] = reindexed["quantity"].fillna(0.0).astype(float)
    return reindexed.sort_values(
        ["stock_code", "week_start"], kind="mergesort"
    ).reset_index(drop=True)


def _compute_cutoff_features(
    hist: pd.DataFrame,
    selection_config: SkuSelectionConfig = DEFAULT_SKU_SELECTION_CONFIG,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute strictly past-only features at every `(stock_code, cutoff_week)` row.

    Returns:
      - `cutoff_df`: one row per `(stock_code, cutoff_week)` with all cutoff-anchored
        lag, rolling, and expanding SKU summary features.
      - `open_lookup`: `(stock_code, week_start, open_qty)` table used for exact
        52-week seasonal lag lookups.
    """
    df = hist.copy()
    is_open = df["open_days"].to_numpy(dtype=np.int64) > 0
    qty = df["quantity"].to_numpy(dtype=np.float64)

    # Mask closed weeks (`open_days == 0`) to NaN so holiday shutdowns do not
    # distort open-week lags, rolling averages, or active rates.
    df["_open_qty"] = np.where(is_open, qty, np.nan)
    df["_open_nonzero"] = np.where(is_open, (qty > 0.0).astype(np.float64), np.nan)

    min_ordinal = dt.date.fromisoformat(str(df["week_start"].min())).toordinal()
    unique_weeks = df["week_start"].unique().tolist()
    week_idx_map = {
        str(w): float((dt.date.fromisoformat(str(w)).toordinal() - min_ordinal) // 7)
        for w in unique_weeks
    }
    df["_week_idx"] = df["week_start"].map(week_idx_map).astype(np.float64)
    week_idx = df["_week_idx"].to_numpy(dtype=np.float64)
    df["_sale_week_idx"] = np.where(is_open & (qty > 0.0), week_idx, np.nan)

    grouped = df.groupby("stock_code", sort=False)

    # 1. Recent open-week lags anchored at cutoff (exact calendar shifts on grid).
    for col_name, shift_steps in RECENT_LAG_STEPS:
        if shift_steps == 0:
            df[col_name] = df["_open_qty"]
        else:
            df[col_name] = grouped["_open_qty"].shift(shift_steps)

    # 2. Rolling open-week statistics over trailing windows strictly <= cutoff.
    for window in ROLLING_WINDOWS:
        roll_qty = grouped["_open_qty"].rolling(window=window, min_periods=1)
        df[f"rolling_mean_{window}w"] = roll_qty.mean().reset_index(level=0, drop=True)
        df[f"rolling_std_{window}w"] = roll_qty.std(ddof=0).reset_index(
            level=0, drop=True
        )
        roll_nz = grouped["_open_nonzero"].rolling(window=window, min_periods=1)
        df[f"rolling_nonzero_rate_{window}w"] = roll_nz.mean().reset_index(
            level=0, drop=True
        )

    # 3. Past-only expanding SKU summary statistics strictly <= cutoff.
    exp_qty = grouped["_open_qty"].expanding(min_periods=1)
    df["sku_hist_mean"] = exp_qty.mean().reset_index(level=0, drop=True)
    df["sku_hist_std"] = exp_qty.std(ddof=0).reset_index(level=0, drop=True)

    exp_nz = grouped["_open_nonzero"].expanding(min_periods=1)
    df["sku_hist_active_rate"] = exp_nz.mean().reset_index(level=0, drop=True)

    df["sku_hist_weeks"] = (grouped.cumcount() + 1).astype(np.float64)

    last_sale_idx = grouped["_sale_week_idx"].ffill()
    df["sku_weeks_since_last_sale"] = df["_week_idx"] - last_sale_idx

    active_rate = df["sku_hist_active_rate"].fillna(0.0).to_numpy(dtype=np.float64)
    segment_code = np.where(
        active_rate >= selection_config.steady_min_active_rate,
        2.0,
        np.where(
            active_rate >= selection_config.moderate_min_active_rate,
            1.0,
            0.0,
        ),
    )
    df["sku_segment_code"] = segment_code

    open_lookup = df[["stock_code", "week_start", "_open_qty"]].rename(
        columns={"week_start": "_lag52_week", "_open_qty": "lag_52"}
    )

    cutoff_feature_cols = [
        "stock_code",
        "week_start",
        *(name for name, _ in RECENT_LAG_STEPS),
        *(
            col
            for w in ROLLING_WINDOWS
            for col in (
                f"rolling_mean_{w}w",
                f"rolling_std_{w}w",
                f"rolling_nonzero_rate_{w}w",
            )
        ),
        "sku_hist_mean",
        "sku_hist_std",
        "sku_hist_active_rate",
        "sku_hist_weeks",
        "sku_weeks_since_last_sale",
        "sku_segment_code",
    ]
    cutoff_df = df[cutoff_feature_cols].rename(columns={"week_start": "cutoff_week"})
    return cutoff_df, open_lookup


def _shift_iso_weeks(week_series: pd.Series, delta_weeks: int) -> pd.Series:
    """Shift a Series of ISO date strings by `delta_weeks` calendar weeks."""
    unique_weeks = week_series.unique().tolist()
    shifted_map = {
        str(w): (
            dt.date.fromisoformat(str(w)) + dt.timedelta(weeks=delta_weeks)
        ).isoformat()
        for w in unique_weeks
    }
    return week_series.map(shifted_map)


def _attach_lag52_and_calendar(
    frame: pd.DataFrame,
    open_lookup: pd.DataFrame,
) -> pd.DataFrame:
    """Attach exact causal `lag_52` and target-week calendar features."""
    out = frame.copy()
    out["_lag52_week"] = _shift_iso_weeks(out["target_week"], -52)

    # Strictly enforce `lag_52_week <= cutoff_week` so even horizon > 52 never leaks.
    out.loc[out["_lag52_week"] > out["cutoff_week"], "_lag52_week"] = ""

    out = out.merge(open_lookup, on=["stock_code", "_lag52_week"], how="left")
    out = out.drop(columns=["_lag52_week"])

    cal_df = _calendar_features_for_weeks(out["target_week"].astype(str).tolist())
    out = out.merge(cal_df, on="target_week", how="left")
    return out


def build_training_frame(
    history: pd.DataFrame,
    origin: str,
    horizons: Sequence[int] = (1, 2, 3, 4),
    *,
    min_history_weeks: int = 4,
    selection_config: SkuSelectionConfig = DEFAULT_SKU_SELECTION_CONFIG,
) -> pd.DataFrame:
    """Build direct multi-horizon supervised training rows strictly <= `origin`.

    Each returned row represents `(stock_code, cutoff_week, horizon)` with
    `target_week = cutoff_week + horizon` satisfying `target_week <= origin`
    and `target_open_days > 0`.
    """
    if min_history_weeks < 1:
        raise ValueError("min_history_weeks must be at least 1")
    if not horizons or any(h < 1 for h in horizons):
        raise ValueError("horizons must contain positive integers")

    empty_cols = [*TRAINING_META_COLUMNS, *FEATURE_COLUMNS]
    hist = _normalize_history_grid(history, origin=origin)
    if hist.empty:
        return pd.DataFrame(columns=empty_cols)

    cutoff_df, open_lookup = _compute_cutoff_features(
        hist, selection_config=selection_config
    )
    eligible_cutoffs = cutoff_df.loc[
        cutoff_df["sku_hist_weeks"] >= float(min_history_weeks)
    ]
    if eligible_cutoffs.empty:
        return pd.DataFrame(columns=empty_cols)

    # Target table comes strictly from `hist` (already filtered to `<= origin`).
    targets = hist.loc[
        hist["open_days"] > 0,
        ["stock_code", "week_start", "open_days", "quantity"],
    ].rename(
        columns={
            "week_start": "target_week",
            "open_days": "target_open_days",
            "quantity": "target",
        }
    )

    horizon_frames: list[pd.DataFrame] = []
    for h in sorted(set(int(step) for step in horizons)):
        step_df = eligible_cutoffs.copy()
        step_df["horizon"] = float(h)
        step_df["target_week"] = _shift_iso_weeks(step_df["cutoff_week"], h)
        merged = step_df.merge(
            targets,
            on=["stock_code", "target_week"],
            how="inner",
        )
        if not merged.empty:
            horizon_frames.append(merged)

    if not horizon_frames:
        return pd.DataFrame(columns=empty_cols)

    combined = pd.concat(horizon_frames, ignore_index=True)
    combined = _attach_lag52_and_calendar(combined, open_lookup)
    combined["target_open_days"] = combined["target_open_days"].astype(np.float64)
    combined["target_month"] = combined["target_month"].astype(np.float64)
    combined["target"] = combined["target"].astype(np.float64)

    for col in FEATURE_COLUMNS:
        combined[col] = combined[col].astype(np.float64)

    combined = combined.sort_values(
        ["stock_code", "cutoff_week", "horizon"], kind="mergesort"
    ).reset_index(drop=True)
    return combined[empty_cols]


def build_prediction_frame(
    history: pd.DataFrame,
    origin: str,
    target_weeks: Sequence[TargetWeek],
    *,
    selection_config: SkuSelectionConfig = DEFAULT_SKU_SELECTION_CONFIG,
) -> pd.DataFrame:
    """Build direct multi-horizon prediction features at `origin` for all SKUs.

    Uses strictly `history` with `week_start <= origin` plus known calendar
    attributes from `target_weeks`. Returns one row per `(stock_code, target_week)`
    sorted deterministically by `(stock_code, horizon)`.
    """
    empty_cols = [*PREDICTION_META_COLUMNS, *FEATURE_COLUMNS]
    if history.empty or not target_weeks:
        return pd.DataFrame(columns=empty_cols)

    hist = _normalize_history_grid(history, origin=origin)
    if hist.empty:
        return pd.DataFrame(columns=empty_cols)

    cutoff_df, open_lookup = _compute_cutoff_features(
        hist, selection_config=selection_config
    )
    # Latest cutoff row <= origin per SKU (on the standard panel this is `origin`).
    # Use `.tail(1)` rather than `.last()` so NaN lags on closed weeks are preserved.
    latest_cutoffs = (
        cutoff_df.groupby("stock_code", sort=True).tail(1).reset_index(drop=True)
    )

    target_df = pd.DataFrame(
        [
            {
                "target_week": t.week_start,
                "horizon": float(t.horizon),
                "target_open_days": float(t.open_days),
            }
            for t in target_weeks
        ]
    )

    # Cross-join every SKU's cutoff features with the requested target weeks.
    latest_cutoffs["_join_key"] = 1
    target_df["_join_key"] = 1
    pred_df = latest_cutoffs.merge(target_df, on="_join_key", how="inner").drop(
        columns=["_join_key"]
    )

    pred_df = _attach_lag52_and_calendar(pred_df, open_lookup)
    pred_df["target_month"] = pred_df["target_month"].astype(np.float64)
    for col in FEATURE_COLUMNS:
        pred_df[col] = pred_df[col].astype(np.float64)

    pred_df = pred_df.sort_values(
        ["stock_code", "horizon"], kind="mergesort"
    ).reset_index(drop=True)
    return pred_df[empty_cols]

"""Rolling-origin backtest runner, summary aggregation, and deterministic I/O."""

from __future__ import annotations

import contextlib
import datetime as dt
import math
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from reorderly.backtest.config import BacktestConfig
from reorderly.backtest.dataset import WeeklyBacktestDataset, load_weekly_dataset
from reorderly.backtest.metrics import bias, in_sample_naive_mae, wape
from reorderly.backtest.models import (
    ForecastModel,
    MovingAverageBaseline,
    NaiveBaseline,
    SeasonalNaiveBaseline,
    TargetWeek,
)
from reorderly.backtest.selection import SelectionSummary, select_eligible_skus

FORECAST_OUTPUT_COLUMNS: tuple[str, ...] = (
    "model",
    "origin",
    "stock_code",
    "segment",
    "target_week",
    "horizon",
    "open_days",
    "actual",
    "p50",
    "p10",
    "p90",
    "in_sample_scale",
    "abs_error",
    "signed_error",
)

SUMMARY_OUTPUT_COLUMNS: tuple[str, ...] = (
    "model",
    "segment",
    "sku_count",
    "origin_count",
    "eval_rows",
    "total_actual",
    "total_predicted",
    "wape",
    "mase",
    "bias",
    "mase_valid_pairs",
    "mase_skipped_zero_scale",
)

SEGMENT_DISPLAY_ORDER: dict[str, int] = {
    "all": 0,
    "steady": 1,
    "moderate": 2,
    "intermittent": 3,
}

CREATE_BACKTEST_FORECASTS_SQL = """
CREATE TABLE backtest_forecasts (
    model TEXT NOT NULL,
    origin TEXT NOT NULL,
    stock_code TEXT NOT NULL,
    segment TEXT NOT NULL,
    target_week TEXT NOT NULL,
    horizon INTEGER NOT NULL,
    open_days INTEGER NOT NULL,
    actual REAL NOT NULL,
    p50 REAL NOT NULL,
    p10 REAL,
    p90 REAL,
    in_sample_scale REAL,
    abs_error REAL NOT NULL,
    signed_error REAL NOT NULL,
    PRIMARY KEY (model, origin, stock_code, target_week)
)
"""

CREATE_BACKTEST_SUMMARY_SQL = """
CREATE TABLE backtest_summary (
    model TEXT NOT NULL,
    segment TEXT NOT NULL,
    sku_count INTEGER NOT NULL,
    origin_count INTEGER NOT NULL,
    eval_rows INTEGER NOT NULL,
    total_actual REAL NOT NULL,
    total_predicted REAL NOT NULL,
    wape REAL,
    mase REAL,
    bias REAL,
    mase_valid_pairs INTEGER NOT NULL,
    mase_skipped_zero_scale INTEGER NOT NULL,
    PRIMARY KEY (model, segment)
)
"""


@dataclass(frozen=True)
class BacktestResult:
    """Complete deterministic output of a rolling-origin backtest run."""

    config: BacktestConfig
    selection: SelectionSummary
    forecasts: pd.DataFrame
    summary: pd.DataFrame


def default_baseline_models(config: BacktestConfig) -> tuple[ForecastModel, ...]:
    """Instantiate the three standard issue #14 baselines from `config`."""
    return (
        NaiveBaseline(),
        SeasonalNaiveBaseline(season_length=config.seasonal_period_weeks),
        MovingAverageBaseline(window=config.moving_average_window),
    )


def _resolve_target_weeks(
    calendar: pd.DataFrame,
    origin: str,
    horizon: int,
) -> list[TargetWeek]:
    """Return evaluable target weeks `(origin + 1w .. origin + horizon*w)`."""
    cal_lookup: dict[str, tuple[int, bool]] = {
        str(ws): (int(od), bool(ev))
        for ws, od, ev in zip(
            calendar["week_start"].astype(str).tolist(),
            calendar["open_days"].astype(int).tolist(),
            calendar["is_evaluable"].astype(bool).tolist(),
            strict=True,
        )
    }
    origin_date = dt.date.fromisoformat(origin)
    targets: list[TargetWeek] = []
    for step in range(1, horizon + 1):
        target_week = (origin_date + dt.timedelta(weeks=step)).isoformat()
        info = cal_lookup.get(target_week)
        if info is None:
            continue
        open_days, is_evaluable = info
        if not is_evaluable:
            continue
        targets.append(
            TargetWeek(week_start=target_week, horizon=step, open_days=open_days)
        )
    return targets


def _compute_in_sample_scales(history: pd.DataFrame) -> dict[str, float]:
    """Compute per-SKU in-sample naive MAE strictly on open weeks in `history`."""
    open_hist = history.loc[history["open_days"] > 0].sort_values(
        ["stock_code", "week_start"], kind="mergesort"
    )
    scales: dict[str, float] = {}
    for sku_key, group in open_hist.groupby("stock_code", sort=True):
        scales[str(sku_key)] = in_sample_naive_mae(
            group["quantity"].to_numpy(dtype=np.float64)
        )
    return scales


def _validate_model_predictions(
    preds: pd.DataFrame,
    *,
    model_name: str,
    origin: str,
    expected_skus: set[str],
    target_weeks: Sequence[TargetWeek],
) -> pd.DataFrame:
    """Validate and normalize a model's prediction frame for one origin."""
    required = {"stock_code", "target_week", "horizon", "p50"}
    missing = required.difference(preds.columns)
    if missing:
        raise ValueError(
            f"Model {model_name!r} at origin {origin} returned missing columns: "
            f"{sorted(missing)}"
        )

    normalized = preds.copy()
    if "p10" not in normalized.columns:
        normalized["p10"] = np.nan
    if "p90" not in normalized.columns:
        normalized["p90"] = np.nan

    normalized["stock_code"] = normalized["stock_code"].astype(str)
    normalized["target_week"] = normalized["target_week"].astype(str)
    normalized["horizon"] = normalized["horizon"].astype(int)
    normalized["p50"] = normalized["p50"].astype(float)
    normalized["p10"] = pd.to_numeric(normalized["p10"], errors="coerce")
    normalized["p90"] = pd.to_numeric(normalized["p90"], errors="coerce")

    if normalized["p50"].isna().any():
        raise ValueError(
            f"Model {model_name!r} at origin {origin} produced NaN p50 predictions"
        )

    expected_pairs = {
        (sku, target.week_start) for sku in expected_skus for target in target_weeks
    }
    actual_pairs = set(
        zip(
            normalized["stock_code"].tolist(),
            normalized["target_week"].tolist(),
            strict=True,
        )
    )
    if len(normalized) != len(expected_pairs) or actual_pairs != expected_pairs:
        raise ValueError(
            f"Model {model_name!r} at origin {origin} returned "
            f"{len(normalized)} rows (unique pairs={len(actual_pairs)}), "
            f"expected {len(expected_pairs)} exact (stock_code, target_week) pairs"
        )

    return normalized[["stock_code", "target_week", "horizon", "p50", "p10", "p90"]]


def _summarize_group(
    group: pd.DataFrame, model_name: str, segment: str
) -> dict[str, object]:
    """Compute WAPE, mean per-(origin, SKU) MASE, and relative bias for a slice."""
    actuals = group["actual"].to_numpy(dtype=np.float64)
    preds = group["p50"].to_numpy(dtype=np.float64)

    pair_stats = group.groupby(["origin", "stock_code"], sort=False).agg(
        pair_mae=("abs_error", "mean"),
        scale=("in_sample_scale", "first"),
    )
    scales = pair_stats["scale"].to_numpy(dtype=np.float64)
    pair_maes = pair_stats["pair_mae"].to_numpy(dtype=np.float64)
    valid_mask = (~np.isnan(scales)) & (scales > 0.0)

    valid_pairs = int(np.sum(valid_mask))
    skipped_zero_scale = int(len(pair_stats) - valid_pairs)
    mean_mase = (
        float(np.mean(pair_maes[valid_mask] / scales[valid_mask]))
        if valid_pairs > 0
        else math.nan
    )

    return {
        "model": model_name,
        "segment": segment,
        "sku_count": int(group["stock_code"].nunique()),
        "origin_count": int(group["origin"].nunique()),
        "eval_rows": int(len(group)),
        "total_actual": float(np.sum(actuals)),
        "total_predicted": float(np.sum(preds)),
        "wape": wape(actuals, preds),
        "mase": mean_mase,
        "bias": bias(actuals, preds),
        "mase_valid_pairs": valid_pairs,
        "mase_skipped_zero_scale": skipped_zero_scale,
    }


def summarize_forecasts(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Aggregate forecast rows into an overall + per-segment leaderboard."""
    if forecasts.empty:
        return pd.DataFrame(columns=list(SUMMARY_OUTPUT_COLUMNS))

    rows: list[dict[str, object]] = []
    for model_key, model_df in forecasts.groupby("model", sort=True):
        model_name = str(model_key)
        rows.append(_summarize_group(model_df, model_name, "all"))
        for seg_key, seg_df in model_df.groupby("segment", sort=True):
            rows.append(_summarize_group(seg_df, model_name, str(seg_key)))

    summary = pd.DataFrame(rows, columns=list(SUMMARY_OUTPUT_COLUMNS))
    summary["_seg_order"] = summary["segment"].map(
        lambda s: SEGMENT_DISPLAY_ORDER.get(str(s), 99)
    )
    summary = summary.sort_values(["_seg_order", "model"], kind="mergesort").drop(
        columns=["_seg_order"]
    )
    return summary.reset_index(drop=True)


def run_backtest(
    dataset: WeeklyBacktestDataset,
    config: BacktestConfig,
    models: Sequence[ForecastModel] | None = None,
) -> BacktestResult:
    """Execute a leakage-proof rolling-origin backtest across models, SKUs, origins."""
    active_models: tuple[ForecastModel, ...] = (
        tuple(models) if models is not None else default_baseline_models(config)
    )
    if not active_models:
        raise ValueError("models must contain at least one ForecastModel")
    model_names = [m.name for m in active_models]
    if len(set(model_names)) != len(model_names):
        raise ValueError(f"Duplicate model names are not allowed: {model_names}")

    selection = select_eligible_skus(
        dataset.panel,
        first_origin=config.first_origin,
        config=config.selection,
    )
    eligible_codes = set(selection.eligible_stock_codes)
    if not eligible_codes:
        empty_forecasts = pd.DataFrame(columns=list(FORECAST_OUTPUT_COLUMNS))
        empty_summary = pd.DataFrame(columns=list(SUMMARY_OUTPUT_COLUMNS))
        return BacktestResult(
            config=config,
            selection=selection,
            forecasts=empty_forecasts,
            summary=empty_summary,
        )

    segment_map = selection.segment_map()
    eligible_panel = dataset.panel.loc[
        dataset.panel["stock_code"].isin(eligible_codes)
    ].copy()

    forecast_frames: list[pd.DataFrame] = []
    for origin in config.origins:
        target_weeks = _resolve_target_weeks(dataset.calendar, origin, config.horizon)
        if not target_weeks:
            continue

        # Strict temporal barrier: models receive ONLY rows with week_start <= origin.
        history = (
            eligible_panel.loc[eligible_panel["week_start"] <= origin]
            .sort_values(["stock_code", "week_start"], kind="mergesort")
            .reset_index(drop=True)
        )
        if history.empty:
            continue
        if str(history["week_start"].max()) > origin:
            raise AssertionError(
                f"Leakage barrier violated at origin {origin}: "
                f"max history week is {history['week_start'].max()}"
            )

        in_sample_scales = _compute_in_sample_scales(history)
        target_week_strs = [t.week_start for t in target_weeks]
        open_days_map = {t.week_start: t.open_days for t in target_weeks}

        # Actuals are looked up separately and NEVER passed to model.predict().
        actual_rows = eligible_panel.loc[
            eligible_panel["week_start"].isin(target_week_strs),
            ["stock_code", "week_start", "quantity"],
        ].rename(columns={"week_start": "target_week", "quantity": "actual"})

        for model in active_models:
            # Pass a defensive copy so no model can mutate shared history in-place.
            raw_preds = model.predict(
                history=history.copy(deep=True),
                origin=origin,
                target_weeks=tuple(target_weeks),
                seed=config.seed,
            )
            preds = _validate_model_predictions(
                raw_preds,
                model_name=model.name,
                origin=origin,
                expected_skus=eligible_codes,
                target_weeks=target_weeks,
            )
            merged = preds.merge(
                actual_rows,
                on=["stock_code", "target_week"],
                how="left",
            )
            merged["actual"] = merged["actual"].fillna(0.0).astype(float)
            merged["model"] = model.name
            merged["origin"] = origin
            merged["segment"] = merged["stock_code"].map(segment_map)
            merged["open_days"] = merged["target_week"].map(open_days_map).astype(int)
            merged["in_sample_scale"] = (
                merged["stock_code"].map(in_sample_scales).astype(float)
            )
            merged["abs_error"] = np.abs(merged["actual"] - merged["p50"])
            merged["signed_error"] = merged["p50"] - merged["actual"]
            forecast_frames.append(merged[list(FORECAST_OUTPUT_COLUMNS)])

    if not forecast_frames:
        empty_forecasts = pd.DataFrame(columns=list(FORECAST_OUTPUT_COLUMNS))
        empty_summary = pd.DataFrame(columns=list(SUMMARY_OUTPUT_COLUMNS))
        return BacktestResult(
            config=config,
            selection=selection,
            forecasts=empty_forecasts,
            summary=empty_summary,
        )

    forecasts = (
        pd.concat(forecast_frames, ignore_index=True)
        .sort_values(["model", "origin", "stock_code", "horizon"], kind="mergesort")
        .reset_index(drop=True)
    )
    summary = summarize_forecasts(forecasts)
    return BacktestResult(
        config=config,
        selection=selection,
        forecasts=forecasts,
        summary=summary,
    )


def save_backtest_csvs(
    result: BacktestResult,
    *,
    forecasts_path: Path | None = None,
    summary_path: Path | None = None,
) -> tuple[Path, Path]:
    """Write deterministic CSV files for per-origin forecasts and summary metrics."""
    f_path = forecasts_path or result.config.forecasts_csv_path
    s_path = summary_path or result.config.summary_csv_path
    f_path.parent.mkdir(parents=True, exist_ok=True)
    s_path.parent.mkdir(parents=True, exist_ok=True)

    result.forecasts.to_csv(
        f_path,
        index=False,
        float_format="%.6f",
        lineterminator="\n",
    )
    result.summary.to_csv(
        s_path,
        index=False,
        float_format="%.6f",
        lineterminator="\n",
    )
    return f_path, s_path


def _clean_sqlite_float(value: object) -> float | None:
    if value is None:
        return None
    val = float(str(value))
    return None if math.isnan(val) else val


def save_backtest_sqlite(result: BacktestResult, db_path: Path) -> None:
    """Persist `backtest_forecasts` and `backtest_summary` tables into SQLite."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("DROP TABLE IF EXISTS backtest_forecasts")
        conn.execute("DROP TABLE IF EXISTS backtest_summary")
        conn.execute(CREATE_BACKTEST_FORECASTS_SQL)
        conn.execute(CREATE_BACKTEST_SUMMARY_SQL)

        forecast_rows = [
            (
                str(model),
                str(origin),
                str(stock_code),
                str(segment),
                str(target_week),
                int(horizon),
                int(open_days),
                float(actual),
                float(p50),
                _clean_sqlite_float(p10),
                _clean_sqlite_float(p90),
                _clean_sqlite_float(in_sample_scale),
                float(abs_error),
                float(signed_error),
            )
            for (
                model,
                origin,
                stock_code,
                segment,
                target_week,
                horizon,
                open_days,
                actual,
                p50,
                p10,
                p90,
                in_sample_scale,
                abs_error,
                signed_error,
            ) in zip(
                result.forecasts["model"].astype(str).tolist(),
                result.forecasts["origin"].astype(str).tolist(),
                result.forecasts["stock_code"].astype(str).tolist(),
                result.forecasts["segment"].astype(str).tolist(),
                result.forecasts["target_week"].astype(str).tolist(),
                result.forecasts["horizon"].astype(int).tolist(),
                result.forecasts["open_days"].astype(int).tolist(),
                result.forecasts["actual"].astype(float).tolist(),
                result.forecasts["p50"].astype(float).tolist(),
                result.forecasts["p10"].tolist(),
                result.forecasts["p90"].tolist(),
                result.forecasts["in_sample_scale"].tolist(),
                result.forecasts["abs_error"].astype(float).tolist(),
                result.forecasts["signed_error"].astype(float).tolist(),
                strict=True,
            )
        ]
        conn.executemany(
            """
            INSERT INTO backtest_forecasts (
                model, origin, stock_code, segment, target_week, horizon,
                open_days, actual, p50, p10, p90, in_sample_scale,
                abs_error, signed_error
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            forecast_rows,
        )

        summary_rows = [
            (
                str(model),
                str(segment),
                int(sku_count),
                int(origin_count),
                int(eval_rows),
                float(total_actual),
                float(total_predicted),
                _clean_sqlite_float(wape_val),
                _clean_sqlite_float(mase_val),
                _clean_sqlite_float(bias_val),
                int(mase_valid_pairs),
                int(mase_skipped_zero_scale),
            )
            for (
                model,
                segment,
                sku_count,
                origin_count,
                eval_rows,
                total_actual,
                total_predicted,
                wape_val,
                mase_val,
                bias_val,
                mase_valid_pairs,
                mase_skipped_zero_scale,
            ) in zip(
                result.summary["model"].astype(str).tolist(),
                result.summary["segment"].astype(str).tolist(),
                result.summary["sku_count"].astype(int).tolist(),
                result.summary["origin_count"].astype(int).tolist(),
                result.summary["eval_rows"].astype(int).tolist(),
                result.summary["total_actual"].astype(float).tolist(),
                result.summary["total_predicted"].astype(float).tolist(),
                result.summary["wape"].tolist(),
                result.summary["mase"].tolist(),
                result.summary["bias"].tolist(),
                result.summary["mase_valid_pairs"].astype(int).tolist(),
                result.summary["mase_skipped_zero_scale"].astype(int).tolist(),
                strict=True,
            )
        ]
        conn.executemany(
            """
            INSERT INTO backtest_summary (
                model, segment, sku_count, origin_count, eval_rows,
                total_actual, total_predicted, wape, mase, bias,
                mase_valid_pairs, mase_skipped_zero_scale
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            summary_rows,
        )


def run_backtest_from_db(
    config: BacktestConfig,
    models: Sequence[ForecastModel] | None = None,
) -> BacktestResult:
    """Load weekly data from SQLite, run the backtest, and persist outputs."""
    dataset = load_weekly_dataset(
        config.db_path,
        exclude_final_partial_week=config.exclude_final_partial_week,
    )
    result = run_backtest(dataset, config, models=models)
    save_backtest_csvs(result)
    if config.write_to_sqlite:
        save_backtest_sqlite(result, config.db_path)
    return result

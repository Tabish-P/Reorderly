"""Command-line interface for running rolling-origin weekly demand backtests."""

from __future__ import annotations

import argparse
import math
import sqlite3
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from reorderly.backtest.config import DEFAULT_BACKTEST_CONFIG
from reorderly.backtest.runner import resolve_models, run_backtest_from_db


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m reorderly.backtest",
        description=(
            "Run leakage-proof rolling-origin weekly backtests for baseline, "
            "statistical, and ML demand models and export deterministic CSVs."
        ),
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_BACKTEST_CONFIG.db_path,
        help="Input SQLite database path (default: data/reorderly.db).",
    )
    parser.add_argument(
        "--forecasts-csv",
        type=Path,
        default=DEFAULT_BACKTEST_CONFIG.forecasts_csv_path,
        help=(
            "Output CSV path for per-origin forecasts "
            "(default: data/backtest_forecasts.csv)."
        ),
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=DEFAULT_BACKTEST_CONFIG.summary_csv_path,
        help=(
            "Output CSV path for leaderboard metrics "
            "(default: data/backtest_summary.csv)."
        ),
    )
    parser.add_argument(
        "--models",
        type=str,
        default="all",
        help=(
            "Model preset or comma-separated names: all, baselines, stats, ml, "
            "naive, seasonal_naive, moving_average, auto_ets, auto_arima, "
            "lightgbm (default: all)."
        ),
    )
    parser.add_argument(
        "--write-sqlite",
        action="store_true",
        help="Also persist backtest_forecasts and backtest_summary into SQLite.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_BACKTEST_CONFIG.seed,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=DEFAULT_BACKTEST_CONFIG.horizon,
        help="Forecast horizon in weeks (default: 4).",
    )
    parser.add_argument(
        "--ma-window",
        type=int,
        default=DEFAULT_BACKTEST_CONFIG.moving_average_window,
        help="Trailing open-week window for moving_average baseline (default: 4).",
    )
    return parser


def _fmt_pct(value: float, width: int = 9) -> str:
    if math.isnan(value):
        return f"{'-':>{width}}"
    return f"{value:>{width - 1}.2%}"


def _fmt_signed_pct(value: float, width: int = 9) -> str:
    if math.isnan(value):
        return f"{'-':>{width}}"
    return f"{value:>+{width - 1}.2%}"


def _fmt_float(value: float, precision: int = 4, width: int = 10) -> str:
    if math.isnan(value):
        return f"{'-':>{width}}"
    return f"{value:>{width}.{precision}f}"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the rolling-origin backtest and print the leaderboard."""
    args = _build_parser().parse_args(argv)
    config = replace(
        DEFAULT_BACKTEST_CONFIG,
        db_path=args.db_path,
        forecasts_csv_path=args.forecasts_csv,
        summary_csv_path=args.summary_csv,
        write_to_sqlite=args.write_sqlite,
        seed=args.seed,
        horizon=args.horizon,
        moving_average_window=args.ma_window,
    )

    started = time.perf_counter()
    try:
        selected_models = resolve_models(args.models, config)
        result = run_backtest_from_db(config, models=selected_models)
    except (FileNotFoundError, ValueError, OSError, sqlite3.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    elapsed = time.perf_counter() - started

    sel = result.selection
    model_list = ", ".join(m.name for m in selected_models)
    print(
        f"Origins ({len(config.origins)}): "
        f"{config.origins[0]} .. {config.origins[-1]} | horizon={config.horizon}w | "
        f"seed={config.seed}"
    )
    print(f"Models ({len(selected_models)}): {model_list}")
    print(
        f"Eligible SKUs at {sel.first_origin}: {len(sel.eligible_skus):,} / "
        f"{sel.total_skus_observed:,} observed "
        f"(steady={sel.segment_counts['steady']:,}, "
        f"moderate={sel.segment_counts['moderate']:,}, "
        f"intermittent={sel.segment_counts['intermittent']:,})"
    )
    print(
        f"Excluded: history<{config.selection.min_history_weeks}w="
        f"{sel.excluded_insufficient_history:,}, "
        f"active<{config.selection.min_active_weeks}w="
        f"{sel.excluded_insufficient_activity:,}, "
        f"inactive_last_{config.selection.recent_window_weeks}w="
        f"{sel.excluded_inactive_recently:,}"
    )

    overall = result.summary.loc[result.summary["segment"] == "all"]
    print("\nOverall leaderboard (all eligible SKUs):")
    print(
        f"{'model':<16} {'WAPE':>9} {'MASE':>9} {'bias':>9} "
        f"{'cov_80':>9} {'fixups':>9} {'time(s)':>9} {'rows':>9}"
    )
    for (
        model_name,
        wape_val,
        mase_val,
        bias_val,
        cov_val,
        fixups_val,
        runtime_val,
        eval_rows,
    ) in zip(
        overall["model"].astype(str).tolist(),
        overall["wape"].astype(float).tolist(),
        overall["mase"].astype(float).tolist(),
        overall["bias"].astype(float).tolist(),
        overall["coverage_80"].astype(float).tolist(),
        overall["quantile_fixups"].astype(int).tolist(),
        overall["runtime_seconds"].astype(float).tolist(),
        overall["eval_rows"].astype(int).tolist(),
        strict=True,
    ):
        print(
            f"{model_name:<16} "
            f"{_fmt_pct(wape_val, 9)} "
            f"{_fmt_float(mase_val, 4, 9)} "
            f"{_fmt_signed_pct(bias_val, 9)} "
            f"{_fmt_pct(cov_val, 9)} "
            f"{fixups_val:>9,} "
            f"{_fmt_float(runtime_val, 2, 9)} "
            f"{eval_rows:>9,}"
        )

    seg_cov = result.summary.loc[
        (result.summary["segment"] != "all") & result.summary["coverage_80"].notna()
    ]
    if not seg_cov.empty:
        print("\n80% interval coverage by SKU segment:")
        print(f"{'model':<16} {'steady':>10} {'moderate':>10} {'intermittent':>14}")
        piv = seg_cov.pivot(index="model", columns="segment", values="coverage_80")
        for model_name in sorted(piv.index.astype(str).tolist()):
            steady_v = (
                float(piv.loc[model_name, "steady"])
                if "steady" in piv.columns
                else math.nan
            )
            mod_v = (
                float(piv.loc[model_name, "moderate"])
                if "moderate" in piv.columns
                else math.nan
            )
            inter_v = (
                float(piv.loc[model_name, "intermittent"])
                if "intermittent" in piv.columns
                else math.nan
            )
            print(
                f"{model_name:<16} "
                f"{_fmt_pct(steady_v, 10)} "
                f"{_fmt_pct(mod_v, 10)} "
                f"{_fmt_pct(inter_v, 14)}"
            )

    print(
        f"\nWrote {config.forecasts_csv_path} ({len(result.forecasts):,} rows) "
        f"and {config.summary_csv_path} in {elapsed:.2f}s"
    )
    if config.write_to_sqlite:
        print(f"Persisted SQLite tables in {config.db_path}")
    return 0

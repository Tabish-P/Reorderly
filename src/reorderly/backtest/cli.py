"""Command-line interface for running the rolling-origin baseline backtest."""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from reorderly.backtest.config import DEFAULT_BACKTEST_CONFIG
from reorderly.backtest.runner import run_backtest_from_db


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m reorderly.backtest",
        description=(
            "Run leakage-proof rolling-origin weekly backtests for baseline "
            "demand models and export deterministic CSVs."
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


def main(argv: Sequence[str] | None = None) -> int:
    """Run the baseline backtest and print a compact leaderboard."""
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
        result = run_backtest_from_db(config)
    except (FileNotFoundError, ValueError, OSError, sqlite3.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    elapsed = time.perf_counter() - started

    sel = result.selection
    print(
        f"Origins ({len(config.origins)}): "
        f"{config.origins[0]} .. {config.origins[-1]} | horizon={config.horizon}w | "
        f"seed={config.seed}"
    )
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
    print(f"{'model':<18} {'WAPE':>10} {'MASE':>10} {'bias':>10} {'rows':>10}")
    for model_name, wape_val, mase_val, bias_val, eval_rows in zip(
        overall["model"].astype(str).tolist(),
        overall["wape"].astype(float).tolist(),
        overall["mase"].astype(float).tolist(),
        overall["bias"].astype(float).tolist(),
        overall["eval_rows"].astype(int).tolist(),
        strict=True,
    ):
        print(
            f"{model_name:<18} "
            f"{wape_val:>9.2%} "
            f"{mase_val:>10.4f} "
            f"{bias_val:>+9.2%} "
            f"{eval_rows:>10,}"
        )

    print(
        f"\nWrote {config.forecasts_csv_path} ({len(result.forecasts):,} rows) "
        f"and {config.summary_csv_path} in {elapsed:.2f}s"
    )
    if config.write_to_sqlite:
        print(f"Persisted SQLite tables in {config.db_path}")
    return 0

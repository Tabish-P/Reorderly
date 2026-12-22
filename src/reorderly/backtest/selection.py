"""Strict past-only SKU eligibility filtering and intermittency segmentation.

All eligibility rules and segment tags are computed exclusively from history
with `week_start <= first_origin`. Using future demand to select or group SKUs
would introduce survivorship bias (data leakage).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from reorderly.backtest.config import DEFAULT_SKU_SELECTION_CONFIG, SkuSelectionConfig

SkuSegment = Literal["steady", "moderate", "intermittent"]


@dataclass(frozen=True)
class EligibleSku:
    """One SKU that passed all past-only eligibility checks at `first_origin`."""

    stock_code: str
    segment: SkuSegment
    first_week: str
    history_calendar_weeks: int
    history_open_weeks: int
    history_active_weeks: int
    recent_active_weeks: int
    active_rate: float
    history_total_quantity: float


@dataclass(frozen=True)
class SelectionSummary:
    """Audit counts and eligible SKU metadata from past-only SKU selection."""

    first_origin: str
    total_skus_observed: int
    eligible_skus: tuple[EligibleSku, ...]
    excluded_insufficient_history: int
    excluded_insufficient_activity: int
    excluded_inactive_recently: int
    segment_counts: dict[str, int]

    @property
    def eligible_stock_codes(self) -> tuple[str, ...]:
        """Sorted tuple of eligible stock codes."""
        return tuple(sku.stock_code for sku in self.eligible_skus)

    def segment_map(self) -> dict[str, SkuSegment]:
        """Mapping from stock_code to its past-only intermittency segment."""
        return {sku.stock_code: sku.segment for sku in self.eligible_skus}


def _assign_segment(active_rate: float, config: SkuSelectionConfig) -> SkuSegment:
    """Classify a SKU into steady / moderate / intermittent from past active rate."""
    if active_rate >= config.steady_min_active_rate:
        return "steady"
    if active_rate >= config.moderate_min_active_rate:
        return "moderate"
    return "intermittent"


def select_eligible_skus(
    panel: pd.DataFrame,
    first_origin: str,
    config: SkuSelectionConfig = DEFAULT_SKU_SELECTION_CONFIG,
) -> SelectionSummary:
    """Filter and segment SKUs strictly using history with `week_start <= first_origin`.

    Exclusion rules are applied in a fixed order so audit counts are mutually
    exclusive and sum to `total_skus_observed - len(eligible_skus)`:
      1. `history_calendar_weeks < config.min_history_weeks`
      2. `history_active_weeks < config.min_active_weeks`
      3. `recent_active_weeks < config.min_recent_active_weeks`
    """
    # Enforce zero future visibility on line 1.
    history = panel.loc[panel["week_start"] <= first_origin].copy()
    if history.empty:
        return SelectionSummary(
            first_origin=first_origin,
            total_skus_observed=0,
            eligible_skus=(),
            excluded_insufficient_history=0,
            excluded_insufficient_activity=0,
            excluded_inactive_recently=0,
            segment_counts={"intermittent": 0, "moderate": 0, "steady": 0},
        )

    origin_date = dt.date.fromisoformat(first_origin)
    recent_cutoff = (
        origin_date - dt.timedelta(weeks=config.recent_window_weeks - 1)
    ).isoformat()

    history["is_open"] = history["open_days"] > 0
    history["is_active"] = (history["open_days"] > 0) & (history["quantity"] > 0.0)
    history["is_recent_active"] = history["is_active"] & (
        history["week_start"] >= recent_cutoff
    )

    stats = (
        history.groupby("stock_code", sort=True)
        .agg(
            first_week=("week_start", "min"),
            history_open_weeks=("is_open", "sum"),
            history_active_weeks=("is_active", "sum"),
            recent_active_weeks=("is_recent_active", "sum"),
            history_total_quantity=("quantity", "sum"),
        )
        .reset_index()
    )

    eligible: list[EligibleSku] = []
    excluded_history = 0
    excluded_activity = 0
    excluded_recent = 0
    segment_counts: dict[str, int] = {
        "intermittent": 0,
        "moderate": 0,
        "steady": 0,
    }

    for (
        stock_code_raw,
        first_week_raw,
        open_weeks_raw,
        active_weeks_raw,
        recent_active_raw,
        total_qty_raw,
    ) in zip(
        stats["stock_code"].astype(str).tolist(),
        stats["first_week"].astype(str).tolist(),
        stats["history_open_weeks"].astype(int).tolist(),
        stats["history_active_weeks"].astype(int).tolist(),
        stats["recent_active_weeks"].astype(int).tolist(),
        stats["history_total_quantity"].astype(float).tolist(),
        strict=True,
    ):
        stock_code = str(stock_code_raw)
        first_week = str(first_week_raw)
        first_date = dt.date.fromisoformat(first_week)
        cal_weeks = ((origin_date - first_date).days // 7) + 1
        open_weeks = int(open_weeks_raw)
        active_weeks = int(active_weeks_raw)
        recent_active = int(recent_active_raw)
        total_qty = float(total_qty_raw)

        if cal_weeks < config.min_history_weeks or open_weeks == 0:
            excluded_history += 1
            continue
        if active_weeks < config.min_active_weeks:
            excluded_activity += 1
            continue
        if recent_active < config.min_recent_active_weeks:
            excluded_recent += 1
            continue

        active_rate = active_weeks / open_weeks
        segment = _assign_segment(active_rate, config)
        segment_counts[segment] += 1
        eligible.append(
            EligibleSku(
                stock_code=stock_code,
                segment=segment,
                first_week=first_week,
                history_calendar_weeks=cal_weeks,
                history_open_weeks=open_weeks,
                history_active_weeks=active_weeks,
                recent_active_weeks=recent_active,
                active_rate=active_rate,
                history_total_quantity=total_qty,
            )
        )

    return SelectionSummary(
        first_origin=first_origin,
        total_skus_observed=len(stats),
        eligible_skus=tuple(eligible),
        excluded_insufficient_history=excluded_history,
        excluded_insufficient_activity=excluded_activity,
        excluded_inactive_recently=excluded_recent,
        segment_counts=segment_counts,
    )

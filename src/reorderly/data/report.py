"""Generate `data/data_quality_report.md` from audited pipeline summaries."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from reorderly.data.aggregate import AggregateSummary
from reorderly.data.clean import CleaningSummary
from reorderly.data.config import DEFAULT_DATASET_CONFIG, DatasetConfig
from reorderly.data.download import DownloadResult
from reorderly.data.mistaken_orders import MistakenOrderSummary
from reorderly.data.raw_loader import RawLoadResult


def _pct(part: int, whole: int) -> str:
    if whole <= 0:
        return "0.00%"
    return f"{(part / whole) * 100:.2f}%"


def _missing_description_detail(*, missing: int, kept: int) -> tuple[str, str]:
    """Count text and action for missing descriptions.

    Missing description is not itself a drop rule. On this dataset every such
    row is removed by another rule, so labelling the row "Kept" contradicts
    the "(0 kept in sales_lines)" count.
    """
    if missing > 0 and kept == 0:
        return (
            f"{missing:,} (none remain in `sales_lines`)",
            "Removed by other rules — missing description is not a drop rule; "
            "these rows were excluded by cancellations, non-product codes, "
            "prices, duplicates, or another rule",
        )
    if kept < missing:
        return (
            f"{missing:,} ({kept:,} kept in `sales_lines`)",
            f"Not a drop rule — {kept:,} remain in `sales_lines`; "
            "the rest were removed by other rules. "
            "SKU grouping uses normalized `StockCode`",
        )
    return (
        f"{missing:,} ({kept:,} kept in `sales_lines`)",
        "**Kept** — missing description is not a drop rule; "
        "SKU grouping uses normalized `StockCode`",
    )


def render_data_quality_report(
    *,
    download: DownloadResult,
    raw_load: RawLoadResult,
    cleaning: CleaningSummary,
    mistaken_orders: MistakenOrderSummary,
    aggregates: AggregateSummary,
    config: DatasetConfig = DEFAULT_DATASET_CONFIG,
) -> str:
    """Render a complete, auditable Markdown data-quality report."""
    cal = aggregates.calendar
    quirks = cleaning.quirks
    total_removed = sum(rule.rows_removed for rule in cleaning.rules)
    missing_description_detail, missing_description_action = (
        _missing_description_detail(
            missing=quirks.missing_description_rows,
            kept=quirks.sales_missing_description_rows,
        )
    )

    lines: list[str] = [
        "# Reorderly — Data Quality Report",
        "",
        "Generated automatically by `make data` (`python -m reorderly.data`).",
        "",
        "## 1. Source Provenance & Integrity",
        "",
        "- **Dataset:** Chen, D. (2012). *Online Retail II* [Dataset]. "
        "UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D (CC BY 4.0).",
        f"- **Workbook:** `{download.xlsx_path}` ({download.size_bytes:,} bytes)",
        f"- **Verified SHA-256:** `{download.sha256}`",
        f"- **SQLite database:** `{raw_load.db_path}`",
        f"- **Cleaned date span:** `{cal.start_date}` to `{cal.end_date}` "
        f"({cal.total_calendar_days:,} calendar days)",
        "",
        "### Raw Workbook Sheets (`raw_lines`)",
        "",
        "| Sheet | Raw rows | Blank rows skipped |",
        "| --- | ---: | ---: |",
    ]

    for sheet in raw_load.sheets:
        lines.append(
            f"| `{sheet.sheet_name}` | {sheet.row_count:,} | "
            f"{sheet.blank_rows_skipped:,} |"
        )
    lines.append(
        f"| **Total (`raw_lines`)** | **{raw_load.total_rows:,}** | "
        f"**{raw_load.total_blank_rows_skipped:,}** |"
    )
    lines.append("")
    lines.append(
        "All-blank worksheet rows (every cell empty) are counted above and "
        "are not inserted into `raw_lines`."
    )

    lines.extend(
        [
            "",
            "## 2. Pipeline Output Summary",
            "",
            "| Table / Metric | Count |",
            "| --- | ---: |",
            f"| `raw_lines` rows (untouched) | {cleaning.raw_rows:,} |",
            f"| Post-overlap rows | {cleaning.post_overlap_rows:,} |",
            f"| `sales_lines` rows (cleaned) | {cleaning.final_sales_rows:,} |",
            f"| `sales_lines` total units | {cleaning.final_sales_units:,} |",
            f"| Mistaken-order units excluded from demand "
            f"| {mistaken_orders.units_excluded:,} |",
            f"| Demand units in daily/weekly aggregates | {aggregates.total_units:,} |",
            f"| Distinct SKUs with remaining demand | {aggregates.distinct_skus:,} |",
            f"| `calendar_days` rows | {cal.total_calendar_days:,} |",
            f"| `daily_sku_sales` rows (open days only) | {aggregates.daily_rows:,} |",
            f"| `daily_sku_sales` zero-filled open-day rows "
            f"| {aggregates.daily_zero_filled_rows:,} |",
            f"| `weekly_sku_sales` rows (Mon–Sun, open weeks only) "
            f"| {aggregates.weekly_rows:,} |",
            f"| `weekly_sku_sales` zero-filled open-week rows "
            f"| {aggregates.weekly_zero_filled_rows:,} |",
            "",
            "Forecast SKU selection (minimum history / activity filters) is "
            "intentionally deferred to a later ticket; SKUs with remaining "
            "unflagged demand are present in `daily_sku_sales` and "
            "`weekly_sku_sales`.",
            "",
            "## 3. Sequential Cleaning Waterfall (`raw_lines` → `sales_lines`)",
            "",
            "Rules are applied in the exact order below so every dropped row is "
            "counted once and the accounting reconciles exactly.",
            "",
            "| # | Rule | Rows before | Rows removed | % of raw | Rows after | Notes |",
            "| ---: | --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )

    for idx, rule in enumerate(cleaning.rules, start=1):
        lines.append(
            f"| {idx} | **{rule.label}** (`{rule.rule_id}`) "
            f"| {rule.rows_before:,} "
            f"| {rule.rows_removed:,} "
            f"| {_pct(rule.rows_removed, cleaning.raw_rows)} "
            f"| {rule.rows_after:,} "
            f"| {rule.notes} |"
        )

    lines.extend(
        [
            "",
            f"**Reconciliation check:** `{cleaning.raw_rows:,} - {total_removed:,} "
            f"= {cleaning.final_sales_rows:,}` (0 silently dropped rows).",
            "",
            "## 4. Independent Quirk Prevalence (Post-Overlap)",
            "",
            "Because a single row can exhibit multiple quirks (for example, an `A` "
            "invoice that also has a negative price and `StockCode = 'B'`), the "
            "table below counts each quirk independently on the "
            f"{cleaning.post_overlap_rows:,} post-overlap rows.",
            "",
            "| Quirk | Post-overlap rows | % post-overlap | Action & rationale |",
            "| --- | ---: | ---: | --- |",
            f"| `C`-prefixed cancellations | {quirks.c_cancellation_rows:,} "
            f"({quirks.c_cancellation_units:,} units) "
            f"| {_pct(quirks.c_cancellation_rows, cleaning.post_overlap_rows)} "
            f"| Policy `{cleaning.returns_policy}` (see below) |",
            f"| Non-`C` non-positive quantities "
            f"| {quirks.non_c_non_positive_qty_rows:,} "
            f"({quirks.non_c_non_positive_qty_units:,} units) "
            f"| {_pct(quirks.non_c_non_positive_qty_rows, cleaning.post_overlap_rows)} "
            "| Excluded (damaged/missing/stock-check adjustments) |",
            f"| `A`-prefixed adjustment invoices | {quirks.a_invoice_rows:,} "
            f"| {_pct(quirks.a_invoice_rows, cleaning.post_overlap_rows)} "
            "| Excluded (bad-debt accounting entries) |",
            f"| Non-product stock codes | {quirks.non_product_code_rows:,} "
            f"| {_pct(quirks.non_product_code_rows, cleaning.post_overlap_rows)} "
            "| Excluded via reviewed list in `CleaningConfig` |",
            f"| Zero or negative unit prices | {quirks.non_positive_price_rows:,} "
            f"({quirks.negative_price_rows:,} `< 0`) "
            f"| {_pct(quirks.non_positive_price_rows, cleaning.post_overlap_rows)} "
            "| Excluded (unpriced/complimentary/adjustment lines) |",
            f"| Exact duplicate rows | {quirks.exact_duplicate_rows:,} "
            f"| {_pct(quirks.exact_duplicate_rows, cleaning.post_overlap_rows)} "
            "| Dropped keeping first `(source_sheet, source_row)` |",
            f"| Missing `Customer ID` | {quirks.missing_customer_id_rows:,} "
            f"({quirks.sales_missing_customer_id_rows:,} kept in `sales_lines`) "
            f"| {_pct(quirks.missing_customer_id_rows, cleaning.post_overlap_rows)} "
            "| **Kept** — SKU demand does not depend on customer ID; dropping ~23% "
            "of guest orders would severely under-forecast demand |",
            f"| Missing `Description` | {missing_description_detail} "
            f"| {_pct(quirks.missing_description_rows, cleaning.post_overlap_rows)} "
            f"| {missing_description_action} |",
            "",
            "### Returns & Cancellations Policy",
            "",
            f"- **Selected policy:** `{cleaning.returns_policy}` (Option a: exclude "
            "`C`-prefixed cancellations from `sales_lines` demand and report them "
            "separately).",
            "- **Forecasting rationale:** Reorder points require predicting gross "
            "customer order demand (units needed on the shelf when orders arrive). "
            "Because returns lag original orders across weeks, netting cancellations "
            "creates artificial negative demand weeks and under-predicts shelf stock.",
            "- **Mistaken orders:** After cleaning, sale lines that a later "
            "same-customer cancellation reverses inside the configured window "
            "are flagged and excluded from daily and weekly demand. Details are "
            "in section 7. Ordinary lagged returns stay out of the series under "
            "the gross-demand policy (see docs/adr/ADR-002-returns-and-cleaning.md).",
            "",
            "### Excluded Non-Product Stock Codes (Post-Overlap Breakdown)",
            "",
        ]
    )

    if cleaning.non_product_breakdown:
        lines.extend(
            [
                "| Normalized `StockCode` | Post-overlap rows |",
                "| --- | ---: |",
            ]
        )
        for code, cnt in cleaning.non_product_breakdown:
            lines.append(f"| `{code}` | {cnt:,} |")
    else:
        lines.append("No non-product stock codes observed.")

    lines.extend(
        [
            "",
            "## 5. Stock-Code Normalization & Unrecognised Non-Standard Codes",
            "",
            f"- **Normalized rows (`UPPER(TRIM(stock_code))` changed value):** "
            f"{cleaning.normalized_code_rows:,}",
        ]
    )

    if cleaning.normalized_code_examples:
        lines.extend(
            [
                "",
                "| Raw `StockCode` | Normalized `StockCode` | Rows |",
                "| --- | --- | ---: |",
            ]
        )
        for raw_code, norm_code, cnt in cleaning.normalized_code_examples:
            lines.append(f"| `{raw_code}` | `{norm_code}` | {cnt:,} |")

    lines.extend(
        ["", "### Unrecognised Non-Standard Stock Codes (Kept for Review)", ""]
    )
    if cleaning.unrecognised_nonstandard_codes:
        lines.extend(
            [
                "Codes kept in `sales_lines` that do not match `^[0-9]{5}[A-Z]*$` and "
                "are not in `known_nonstandard_product_codes` / prefixes "
                f"({', '.join(config.cleaning.known_nonstandard_product_prefixes)}*, "
                f"{', '.join(config.cleaning.known_nonstandard_product_codes)}):",
                "",
                "| `StockCode` | Kept rows | Sample description |",
                "| --- | ---: | --- |",
            ]
        )
        for code, cnt, desc in cleaning.unrecognised_nonstandard_codes:
            desc_text = desc if desc is not None else "*(missing)*"
            lines.append(f"| `{code}` | {cnt:,} | {desc_text} |")
    else:
        lines.append(
            "None — every kept non-standard stock code is on the reviewed real-product "
            "allow-list (`DCGS*`, `SP1002`)."
        )

    lines.extend(
        [
            "",
            "## 6. Calendar & No-Transaction Days",
            "",
            "| Day classification | Days | Zero-filled in `daily_sku_sales`? |",
            "| --- | ---: | --- |",
            f"| `open` (≥1 cleaned sale) | {cal.open_days:,} "
            "| Yes (from SKU first sale) |",
            f"| `closed_saturday` | {cal.closed_saturday_days:,} | No (store closed) |",
            f"| `closed_holiday` | {cal.closed_holiday_days:,} "
            "| No (holiday / shutdown) |",
            f"| `unexplained_gap` | {cal.unexplained_gap_days:,} "
            "| No (unexplained silence) |",
            f"| **Total calendar days** | **{cal.total_calendar_days:,}** | — |",
            "",
            f"- **Total no-sales days:** {cal.no_sales_days:,}",
            f"- **Open weeks (Mon–Sun, `open_days > 0`):** {aggregates.open_weeks:,} "
            f"(fully closed weeks skipped: {aggregates.fully_closed_weeks:,})",
            f"- **Saturdays with sales (labeled `open`):** "
            f"{', '.join(cal.open_saturdays) if cal.open_saturdays else 'None'}",
            "",
            "### Closed Holidays & Shutdowns (`closed_holiday`)",
            "",
            "The closed-holiday list in `config.py` was set from the observed "
            "no-sales days, so a count of 0 unexplained gaps is partly by "
            "construction.",
            "",
        ]
    )

    if cal.closed_holidays:
        lines.extend(
            [
                "| Date | Closure reason |",
                "| --- | --- |",
            ]
        )
        for day_iso, reason in cal.closed_holidays:
            lines.append(f"| `{day_iso}` | {reason} |")
    else:
        lines.append("None observed in dataset date range.")

    lines.extend(["", "### Unexplained No-Sales Gaps (`unexplained_gap`)", ""])
    if cal.unexplained_gaps:
        for day_iso in cal.unexplained_gaps:
            lines.append(f"- `{day_iso}`")
    else:
        lines.append(
            "None — every no-sales day is accounted for as a regular Saturday "
            "closure or a known UK holiday / Christmas–New Year shutdown."
        )

    lines.extend(
        [
            "",
            "## 7. Mistaken Order/Cancel Pairs",
            "",
        ]
    )
    if not mistaken_orders.applied:
        lines.extend(
            [
                "Matching was not applied because `returns_policy` is "
                f"`{mistaken_orders.returns_policy}`. Under `net`, cancellation "
                "lines already remain in `sales_lines`, so flagging the sale as "
                "well would remove the same units twice.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "A sale line is flagged when a later cancellation by the same "
                "customer and SKU offsets most of the order inside the time "
                "window. Flagged rows stay in `sales_lines` and are omitted from "
                "`daily_sku_sales` and `weekly_sku_sales`. `raw_lines` is unchanged.",
                "",
                f"- **Time window:** {mistaken_orders.window_minutes} minutes "
                "(cancel strictly after the order)",
                f"- **Minimum offset:** {mistaken_orders.min_offset_ratio:.0%} "
                "of the order quantity",
                f"- **Minimum order quantity:** {mistaken_orders.min_quantity}",
                "- **Tie-break:** nearest earlier order; equal timestamps use "
                "the earlier `(source_sheet, source_row)`",
                f"- **Matched pairs:** {mistaken_orders.pair_count:,}",
                f"- **Units excluded from demand:** {mistaken_orders.units_excluded:,}",
                "",
            ]
        )
        top_matches = mistaken_orders.top_matches[:10]
        if top_matches:
            lines.extend(
                [
                    "### Top matched cases",
                    "",
                    "| SKU | Invoice | Quantity | Customer | Cancellation invoice "
                    "| Minutes between |",
                    "| --- | --- | ---: | --- | --- | ---: |",
                ]
            )
            for match in top_matches:
                lines.append(
                    f"| `{match.stock_code}` | `{match.invoice}` | "
                    f"{match.quantity:,} | `{match.customer_id}` | "
                    f"`{match.cancel_invoice}` | {match.minutes_between:,} |"
                )
            lines.append("")
        else:
            lines.extend(["No mistaken order/cancel pairs were flagged.", ""])

        lines.extend(
            [
                "A SKU whose every sale line is flagged is omitted from the daily "
                "and weekly series, because it has no remaining demand. The flagged "
                "rows remain in `sales_lines` for audit.",
                "",
            ]
        )

    return "\n".join(lines)


def write_data_quality_report(
    *,
    download: DownloadResult,
    raw_load: RawLoadResult,
    cleaning: CleaningSummary,
    mistaken_orders: MistakenOrderSummary,
    aggregates: AggregateSummary,
    config: DatasetConfig = DEFAULT_DATASET_CONFIG,
) -> Path:
    """Render and atomically write the Markdown data-quality report to disk."""
    content = render_data_quality_report(
        download=download,
        raw_load=raw_load,
        cleaning=cleaning,
        mistaken_orders=mistaken_orders,
        aggregates=aggregates,
        config=config,
    )
    output_path = config.report_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_report: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=".report-",
            suffix=".md",
            delete=False,
        ) as handle:
            tmp_report = Path(handle.name)
            handle.write(content)

        os.replace(tmp_report, output_path)
        tmp_report = None
        return output_path
    finally:
        if tmp_report is not None and tmp_report.exists():
            tmp_report.unlink()

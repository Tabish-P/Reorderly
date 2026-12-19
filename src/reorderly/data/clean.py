"""Audited cleaning pipeline transforming `raw_lines` into `sales_lines`.

Every dropping rule records its exact before/removed/after counts in a
sequential waterfall and verifies the invariant:
    raw_rows - sum(rule.rows_removed) == final_sales_rows
so no row can ever be dropped silently.
"""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from dataclasses import dataclass

import pandas as pd

from reorderly.data.config import (
    DEFAULT_DATASET_CONFIG,
    DatasetConfig,
    ReturnsPolicy,
)

STANDARD_STOCK_CODE_RE = re.compile(r"^[0-9]{5}[A-Z]*$")

BUSINESS_COLUMNS: tuple[str, ...] = (
    "invoice",
    "stock_code",
    "description",
    "quantity",
    "invoice_date",
    "price",
    "customer_id",
    "country",
)

CREATE_SALES_LINES_SQL = """
CREATE TABLE sales_lines (
    source_sheet TEXT NOT NULL,
    source_row INTEGER NOT NULL,
    invoice TEXT NOT NULL,
    stock_code TEXT NOT NULL,
    raw_stock_code TEXT NOT NULL,
    description TEXT,
    quantity INTEGER NOT NULL,
    invoice_date TEXT NOT NULL,
    sale_date TEXT NOT NULL,
    price REAL NOT NULL,
    revenue REAL NOT NULL,
    customer_id TEXT,
    country TEXT,
    mistaken_order INTEGER NOT NULL DEFAULT 0,
    matched_cancel_invoice TEXT,
    matched_cancel_date TEXT,
    PRIMARY KEY (source_sheet, source_row)
)
"""

CREATE_SALES_LINES_INDEXES_SQL: tuple[str, ...] = (
    "CREATE INDEX idx_sales_lines_sku_date ON sales_lines (stock_code, sale_date)",
    "CREATE INDEX idx_sales_lines_sale_date ON sales_lines (sale_date)",
    "CREATE INDEX idx_sales_lines_mistaken ON sales_lines (mistaken_order)",
)

INSERT_SALES_LINE_SQL = """
INSERT INTO sales_lines (
    source_sheet,
    source_row,
    invoice,
    stock_code,
    raw_stock_code,
    description,
    quantity,
    invoice_date,
    sale_date,
    price,
    revenue,
    customer_id,
    country,
    mistaken_order,
    matched_cancel_invoice,
    matched_cancel_date
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


@dataclass(frozen=True)
class CleaningRuleAudit:
    """Count of rows removed by one sequential cleaning rule."""

    rule_id: str
    label: str
    rows_before: int
    rows_removed: int
    rows_after: int
    notes: str = ""


@dataclass(frozen=True)
class IndependentQuirkCounts:
    """Prevalence of each quirk measured independently after overlap dedupe."""

    c_cancellation_rows: int
    c_cancellation_units: int
    non_c_non_positive_qty_rows: int
    non_c_non_positive_qty_units: int
    a_invoice_rows: int
    non_product_code_rows: int
    non_positive_price_rows: int
    negative_price_rows: int
    exact_duplicate_rows: int
    missing_customer_id_rows: int
    missing_description_rows: int
    sales_missing_customer_id_rows: int
    sales_missing_description_rows: int


@dataclass(frozen=True)
class CleaningSummary:
    """Full audit record of transforming `raw_lines` into `sales_lines`."""

    raw_rows: int
    post_overlap_rows: int
    final_sales_rows: int
    final_sales_units: int
    distinct_skus: int
    returns_policy: ReturnsPolicy
    rules: tuple[CleaningRuleAudit, ...]
    quirks: IndependentQuirkCounts
    normalized_code_rows: int
    normalized_code_examples: tuple[tuple[str, str, int], ...]
    non_product_breakdown: tuple[tuple[str, int], ...]
    unrecognised_nonstandard_codes: tuple[tuple[str, int, str | None], ...]


def _normalize_stock_code(value: object) -> str:
    """Normalize a stock code by trimming whitespace and upper-casing."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value).strip().upper()


def _find_sheet_overlap_mask(
    df: pd.DataFrame,
    sheet_names: tuple[str, ...],
) -> pd.Series[bool]:
    """Identify exact cross-sheet overlap duplicate rows in the earlier sheet.

    Computes the date overlap window between `sheet_names[0]` and
    `sheet_names[1]`, then performs a multiset intersection by 8 business
    columns so only genuine cross-sheet overlap copies are flagged (leaving
    within-sheet exact duplicates intact for the dedicated duplicate rule).
    """
    mask: pd.Series[bool] = pd.Series(False, index=df.index, dtype=bool)
    if len(sheet_names) < 2 or df.empty:
        return mask

    first_sheet, second_sheet = sheet_names[0], sheet_names[1]
    in_first = (df["source_sheet"] == first_sheet) & df["invoice_date"].notna()
    in_second = (df["source_sheet"] == second_sheet) & df["invoice_date"].notna()
    if not bool(in_first.any()) or not bool(in_second.any()):
        return mask

    overlap_start = str(df.loc[in_second, "invoice_date"].min())
    overlap_end = str(df.loc[in_first, "invoice_date"].max())
    if overlap_start > overlap_end:
        return mask

    first_window = df.loc[
        in_first
        & (df["invoice_date"] >= overlap_start)
        & (df["invoice_date"] <= overlap_end)
    ]
    second_window = df.loc[
        in_second
        & (df["invoice_date"] >= overlap_start)
        & (df["invoice_date"] <= overlap_end)
    ]
    if first_window.empty or second_window.empty:
        return mask

    second_counts: Counter[tuple[object, ...]] = Counter(
        second_window[list(BUSINESS_COLUMNS)].itertuples(index=False, name=None)
    )
    matched_indices: list[int] = []
    for row_idx, key in zip(
        first_window.index,
        first_window[list(BUSINESS_COLUMNS)].itertuples(index=False, name=None),
        strict=True,
    ):
        if second_counts[key] > 0:
            second_counts[key] -= 1
            matched_indices.append(int(row_idx))

    if matched_indices:
        mask.loc[matched_indices] = True
    return mask


def _is_standard_product_code(code: str) -> bool:
    return bool(STANDARD_STOCK_CODE_RE.match(code))


def _load_raw_dataframe(conn: sqlite3.Connection) -> pd.DataFrame:
    """Read `raw_lines` deterministically ordered by `(source_sheet, source_row)`."""
    columns = [
        "source_sheet",
        "source_row",
        "invoice",
        "stock_code",
        "description",
        "quantity",
        "invoice_date",
        "price",
        "customer_id",
        "country",
    ]
    rows = conn.execute(
        f"SELECT {', '.join(columns)} FROM raw_lines ORDER BY source_sheet, source_row"
    ).fetchall()
    return pd.DataFrame(rows, columns=columns)


def clean_raw_lines(
    conn: sqlite3.Connection,
    config: DatasetConfig = DEFAULT_DATASET_CONFIG,
) -> CleaningSummary:
    """Clean `raw_lines` into `sales_lines` inside `conn` and return audit stats."""
    cleaning = config.cleaning
    raw_df = _load_raw_dataframe(conn)
    raw_rows = len(raw_df)

    rules: list[CleaningRuleAudit] = []

    def apply_drop(
        current: pd.DataFrame,
        drop_mask: pd.Series[bool],
        *,
        rule_id: str,
        label: str,
        notes: str = "",
    ) -> pd.DataFrame:
        rows_before = len(current)
        rows_removed = int(drop_mask.sum())
        kept = current.loc[~drop_mask]
        rows_after = len(kept)
        rules.append(
            CleaningRuleAudit(
                rule_id=rule_id,
                label=label,
                rows_before=rows_before,
                rows_removed=rows_removed,
                rows_after=rows_after,
                notes=notes,
            )
        )
        return kept

    # 1. Deduplicate the two-sheet overlap window once (keep Year 2010-2011 copy).
    overlap_mask = _find_sheet_overlap_mask(raw_df, config.sheet_names)
    post_overlap = apply_drop(
        raw_df,
        overlap_mask,
        rule_id="sheet_overlap_dedupe",
        label="Sheet overlap de-duplication",
        notes=(
            f"Removed exact duplicate rows from {config.sheet_names[0]!r} "
            f"already present in {config.sheet_names[1]!r}"
            if len(config.sheet_names) >= 2
            else "Single sheet configured; no cross-sheet overlap"
        ),
    ).copy()
    post_overlap_rows = len(post_overlap)

    # Precompute normalized stock codes and invoice prefixes on post-overlap rows.
    raw_codes: pd.Series[str] = post_overlap["stock_code"].fillna("").astype(str)
    norm_codes: pd.Series[str] = pd.Series(
        [_normalize_stock_code(val) for val in post_overlap["stock_code"].tolist()],
        index=post_overlap.index,
        dtype="object",
    )
    post_overlap["raw_stock_code"] = raw_codes
    post_overlap["norm_stock_code"] = norm_codes

    invoice_upper: pd.Series[str] = (
        post_overlap["invoice"].fillna("").astype(str).str.strip().str.upper()
    )
    qty_num = pd.to_numeric(post_overlap["quantity"], errors="coerce")
    price_num = pd.to_numeric(post_overlap["price"], errors="coerce")

    is_missing_date: pd.Series[bool] = post_overlap["invoice_date"].isna() | (
        post_overlap["invoice_date"].astype(str).str.strip() == ""
    )
    is_a_invoice: pd.Series[bool] = invoice_upper.str.startswith("A")
    is_c_invoice: pd.Series[bool] = invoice_upper.str.startswith("C")
    is_non_c_non_pos_qty: pd.Series[bool] = (~is_c_invoice) & (
        qty_num.isna() | (qty_num <= 0)
    )
    is_non_product: pd.Series[bool] = pd.Series(
        [
            (code == "") or cleaning.is_non_product_code(code)
            for code in norm_codes.tolist()
        ],
        index=post_overlap.index,
        dtype=bool,
    )
    is_non_pos_price: pd.Series[bool] = price_num.isna() | (price_num <= 0)
    is_neg_price: pd.Series[bool] = price_num.notna() & (price_num < 0)
    is_exact_dup_post_overlap: pd.Series[bool] = post_overlap.duplicated(
        subset=list(BUSINESS_COLUMNS),
        keep="first",
    )

    # Audit stock-code normalization (casing/whitespace changes).
    changed_code_mask = (raw_codes != "") & (raw_codes != norm_codes)
    normalized_code_rows = int(changed_code_mask.sum())
    code_change_counter: Counter[tuple[str, str]] = Counter(
        zip(
            raw_codes.loc[changed_code_mask].tolist(),
            norm_codes.loc[changed_code_mask].tolist(),
            strict=True,
        )
    )
    normalized_code_examples = tuple(
        (raw_c, norm_c, cnt)
        for (raw_c, norm_c), cnt in code_change_counter.most_common(10)
    )

    # Breakdown of excluded non-product codes on post-overlap rows.
    non_prod_counter: Counter[str] = Counter(
        code if code else "<MISSING>"
        for code in norm_codes.loc[is_non_product].tolist()
    )
    non_product_breakdown = tuple(non_prod_counter.most_common())

    # Capture independent quirk counts before sequential drops.
    c_units = int(qty_num.loc[is_c_invoice].fillna(0).sum())
    non_c_neg_units = int(qty_num.loc[is_non_c_non_pos_qty].fillna(0).sum())
    missing_cust_post_overlap = int(post_overlap["customer_id"].isna().sum())
    missing_desc_post_overlap = int(post_overlap["description"].isna().sum())

    # 2. Sequential cleaning waterfall.
    df = apply_drop(
        post_overlap,
        is_missing_date,
        rule_id="missing_invoice_date",
        label="Missing invoice date",
        notes="Timestamp required for daily and weekly series",
    )
    df = apply_drop(
        df,
        is_a_invoice.loc[df.index],
        rule_id="a_adjustment_invoices",
        label="A-prefixed adjustment invoices",
        notes="Accounting bad-debt adjustments, not product demand",
    )
    if cleaning.returns_policy == "exclude":
        df = apply_drop(
            df,
            is_c_invoice.loc[df.index],
            rule_id="c_cancellations",
            label="C-prefixed cancellation invoices",
            notes=(
                "Policy = 'exclude' (Option a): excluded from gross demand "
                f"and reported separately ({c_units:,} units)"
            ),
        )
    else:
        rules.append(
            CleaningRuleAudit(
                rule_id="c_cancellations",
                label="C-prefixed cancellation invoices",
                rows_before=len(df),
                rows_removed=0,
                rows_after=len(df),
                notes=(
                    "Policy = 'net' (Option b): retained to net against sales "
                    f"({int(is_c_invoice.loc[df.index].sum()):,} rows)"
                ),
            )
        )

    df = apply_drop(
        df,
        is_non_c_non_pos_qty.loc[df.index],
        rule_id="non_c_non_positive_quantity",
        label="Non-C non-positive quantities",
        notes="Inventory write-offs, damaged stock, or manual stock checks",
    )
    df = apply_drop(
        df,
        is_non_product.loc[df.index],
        rule_id="non_product_stock_codes",
        label="Non-product stock codes",
        notes="Postage, fees, discounts, samples, test items, vouchers, adjustments",
    )
    df = apply_drop(
        df,
        is_non_pos_price.loc[df.index],
        rule_id="non_positive_price",
        label="Zero or negative unit prices",
        notes="Complimentary/unpriced lines or accounting adjustments",
    )

    dup_mask = df.duplicated(subset=list(BUSINESS_COLUMNS), keep="first")
    df = apply_drop(
        df,
        dup_mask,
        rule_id="exact_duplicates",
        label="Exact duplicate transaction lines",
        notes=(
            "Dropped identical 8-column rows after overlap removal, "
            "keeping first occurrence by (source_sheet, source_row)"
        ),
    )

    # Verify the accounting invariant: zero silently dropped rows.
    total_removed = sum(rule.rows_removed for rule in rules)
    if raw_rows - total_removed != len(df):
        raise RuntimeError(
            f"Cleaning reconciliation failed: {raw_rows} - {total_removed} != {len(df)}"
        )

    # Identify unrecognised non-standard stock codes kept in `sales_lines` for review.
    kept_codes: list[str] = df["norm_stock_code"].tolist()
    kept_descs: list[object] = df["description"].tolist()
    unrec_counts: Counter[str] = Counter()
    unrec_sample_desc: dict[str, str | None] = {}
    for code, desc in zip(kept_codes, kept_descs, strict=True):
        if not _is_standard_product_code(code) and not (
            cleaning.is_known_nonstandard_product(code)
        ):
            unrec_counts[code] += 1
            if code not in unrec_sample_desc and desc is not None:
                unrec_sample_desc[code] = str(desc)
    unrecognised_nonstandard_codes = tuple(
        (code, cnt, unrec_sample_desc.get(code))
        for code, cnt in unrec_counts.most_common()
    )

    # Persist `sales_lines` into SQLite.
    conn.execute("DROP TABLE IF EXISTS sales_lines")
    conn.execute(CREATE_SALES_LINES_SQL)

    if not df.empty:
        sheets_col: list[str] = df["source_sheet"].astype(str).tolist()
        rows_col: list[int] = df["source_row"].astype(int).tolist()
        invoices_col: list[str] = df["invoice"].astype(str).str.strip().tolist()
        norm_col: list[str] = df["norm_stock_code"].astype(str).tolist()
        raw_col: list[str] = df["raw_stock_code"].astype(str).tolist()
        desc_col: list[object] = df["description"].tolist()
        qty_col: list[int] = df["quantity"].astype(int).tolist()
        date_col: list[str] = df["invoice_date"].astype(str).tolist()
        price_col: list[float] = df["price"].astype(float).tolist()
        cust_col: list[object] = df["customer_id"].tolist()
        country_col: list[object] = df["country"].tolist()

        rows_to_insert = [
            (
                sheet,
                row_num,
                invoice,
                norm_code,
                raw_code,
                None if pd.isna(desc) else str(desc),
                qty_int,
                inv_date,
                inv_date[:10],
                price_flt,
                round(qty_int * price_flt, 4),
                None if pd.isna(cust) else str(cust),
                None if pd.isna(country) else str(country),
                0,
                None,
                None,
            )
            for (
                sheet,
                row_num,
                invoice,
                norm_code,
                raw_code,
                desc,
                qty_int,
                inv_date,
                price_flt,
                cust,
                country,
            ) in zip(
                sheets_col,
                rows_col,
                invoices_col,
                norm_col,
                raw_col,
                desc_col,
                qty_col,
                date_col,
                price_col,
                cust_col,
                country_col,
                strict=True,
            )
        ]
        conn.executemany(INSERT_SALES_LINE_SQL, rows_to_insert)

    for index_sql in CREATE_SALES_LINES_INDEXES_SQL:
        conn.execute(index_sql)

    final_sales_units = int(df["quantity"].sum()) if not df.empty else 0
    distinct_skus = int(df["norm_stock_code"].nunique()) if not df.empty else 0

    quirks = IndependentQuirkCounts(
        c_cancellation_rows=int(is_c_invoice.sum()),
        c_cancellation_units=c_units,
        non_c_non_positive_qty_rows=int(is_non_c_non_pos_qty.sum()),
        non_c_non_positive_qty_units=non_c_neg_units,
        a_invoice_rows=int(is_a_invoice.sum()),
        non_product_code_rows=int(is_non_product.sum()),
        non_positive_price_rows=int(is_non_pos_price.sum()),
        negative_price_rows=int(is_neg_price.sum()),
        exact_duplicate_rows=int(is_exact_dup_post_overlap.sum()),
        missing_customer_id_rows=missing_cust_post_overlap,
        missing_description_rows=missing_desc_post_overlap,
        sales_missing_customer_id_rows=int(df["customer_id"].isna().sum()),
        sales_missing_description_rows=int(df["description"].isna().sum()),
    )

    return CleaningSummary(
        raw_rows=raw_rows,
        post_overlap_rows=post_overlap_rows,
        final_sales_rows=len(df),
        final_sales_units=final_sales_units,
        distinct_skus=distinct_skus,
        returns_policy=cleaning.returns_policy,
        rules=tuple(rules),
        quirks=quirks,
        normalized_code_rows=normalized_code_rows,
        normalized_code_examples=normalized_code_examples,
        non_product_breakdown=non_product_breakdown,
        unrecognised_nonstandard_codes=unrecognised_nonstandard_codes,
    )

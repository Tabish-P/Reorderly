"""Read-only SQLite query functions backing the FastAPI routes."""

from __future__ import annotations

import datetime as dt
import sqlite3

from reorderly.api.db import DatabaseUnavailableError
from reorderly.api.schemas import (
    DailyProductSalesResponse,
    DailySalesPoint,
    DateRange,
    HealthResponse,
    ProductListResponse,
    ProductSalesResponse,
    ProductSummary,
    SalesGrain,
    WeeklyProductSalesResponse,
    WeeklySalesPoint,
)


class ProductNotFoundError(LookupError):
    """Raised when a requested normalized SKU does not exist in the catalog."""

    def __init__(self, stock_code: str) -> None:
        self.stock_code = stock_code
        super().__init__(f"Product '{stock_code}' not found.")


REQUIRED_TABLES: tuple[str, ...] = (
    "sales_lines",
    "calendar_days",
    "daily_sku_sales",
    "weekly_sku_sales",
)

# Shared CTE deriving each SKU's catalog summary and representative description.
# Representative description rule (Option B): most recent trimmed non-empty
# description, tie-broken by occurrence count DESC, then description ASC.
_PRODUCT_CATALOG_CTE = """
WITH sku_desc AS (
    SELECT
        stock_code,
        TRIM(description) AS description,
        COUNT(*) AS desc_count,
        MAX(invoice_date) AS last_invoice_date
    FROM sales_lines
    WHERE mistaken_order = 0
      AND description IS NOT NULL
      AND TRIM(description) != ''
    GROUP BY stock_code, TRIM(description)
),
rep_desc AS (
    SELECT stock_code, description
    FROM (
        SELECT
            stock_code,
            description,
            ROW_NUMBER() OVER (
                PARTITION BY stock_code
                ORDER BY last_invoice_date DESC, desc_count DESC, description ASC
            ) AS rn
        FROM sku_desc
    )
    WHERE rn = 1
),
sku_stats AS (
    SELECT
        stock_code,
        MIN(sale_date) AS first_sale_date,
        MAX(sale_date) AS last_sale_date,
        SUM(quantity) AS total_units,
        ROUND(SUM(revenue), 4) AS total_revenue,
        COUNT(*) AS open_days_with_sales
    FROM daily_sku_sales
    WHERE line_count > 0
    GROUP BY stock_code
),
catalog AS (
    SELECT
        s.stock_code,
        r.description,
        s.first_sale_date,
        s.last_sale_date,
        s.total_units,
        s.total_revenue,
        s.open_days_with_sales
    FROM sku_stats s
    LEFT JOIN rep_desc r ON r.stock_code = s.stock_code
)
"""


def _ensure_required_tables(conn: sqlite3.Connection) -> None:
    """Verify all tables produced by `make data` exist in the SQLite database."""
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'"
    ).fetchall()
    existing = {str(row["name"]) for row in rows}
    missing = [table for table in REQUIRED_TABLES if table not in existing]
    if missing:
        raise DatabaseUnavailableError(
            "Database is missing required tables: "
            f"{', '.join(missing)}. Run `make data` to rebuild."
        )


def _escape_like_pattern(term: str) -> str:
    """Escape SQL LIKE wildcards so user search strings match literally."""
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def fetch_health_summary(conn: sqlite3.Connection) -> HealthResponse:
    """Verify database readiness and return the cleaned sales date span."""
    try:
        _ensure_required_tables(conn)
        row = conn.execute(
            """
            SELECT
                MIN(sale_date) AS first_sale_date,
                MAX(sale_date) AS last_sale_date
            FROM sales_lines
            WHERE mistaken_order = 0
            """
        ).fetchone()
    except sqlite3.Error as exc:
        raise DatabaseUnavailableError(f"Database health query failed: {exc}") from exc

    first_raw = row["first_sale_date"] if row is not None else None
    last_raw = row["last_sale_date"] if row is not None else None

    return HealthResponse(
        status="ok",
        db_available=True,
        data_date_range=DateRange(
            first_sale_date=(
                dt.date.fromisoformat(str(first_raw)) if first_raw is not None else None
            ),
            last_sale_date=(
                dt.date.fromisoformat(str(last_raw)) if last_raw is not None else None
            ),
        ),
    )


def fetch_products(
    conn: sqlite3.Connection,
    *,
    limit: int,
    offset: int,
    search: str | None = None,
) -> ProductListResponse:
    """List paginated SKU summaries with optional case-insensitive search."""
    cleaned_search = search.strip() if search is not None else ""
    where_clause = ""
    filter_params: list[object] = []
    if cleaned_search:
        pattern = f"%{_escape_like_pattern(cleaned_search.lower())}%"
        where_clause = (
            "WHERE LOWER(stock_code) LIKE ? ESCAPE '\\' "
            "OR LOWER(COALESCE(description, '')) LIKE ? ESCAPE '\\'"
        )
        filter_params.extend([pattern, pattern])

    page_sql = f"""
    {_PRODUCT_CATALOG_CTE}
    SELECT
        stock_code,
        description,
        first_sale_date,
        last_sale_date,
        total_units,
        total_revenue,
        open_days_with_sales,
        COUNT(*) OVER () AS total_count
    FROM catalog
    {where_clause}
    ORDER BY total_units DESC, stock_code ASC
    LIMIT ? OFFSET ?
    """

    try:
        rows = conn.execute(page_sql, [*filter_params, limit, offset]).fetchall()
        if rows:
            total = int(rows[0]["total_count"])
        elif offset > 0:
            # When offset exceeds total matching rows, the window query returns
            # zero rows; compute the true total so pagination metadata stays exact.
            count_sql = f"""
            {_PRODUCT_CATALOG_CTE}
            SELECT COUNT(*) AS total_count
            FROM catalog
            {where_clause}
            """
            count_row = conn.execute(count_sql, filter_params).fetchone()
            total = int(count_row["total_count"]) if count_row is not None else 0
        else:
            total = 0
    except sqlite3.Error as exc:
        raise DatabaseUnavailableError(f"Product catalog query failed: {exc}") from exc

    items = [
        ProductSummary(
            stock_code=str(row["stock_code"]),
            description=(
                str(row["description"]) if row["description"] is not None else None
            ),
            first_sale_date=dt.date.fromisoformat(str(row["first_sale_date"])),
            last_sale_date=dt.date.fromisoformat(str(row["last_sale_date"])),
            total_units=int(row["total_units"]),
            total_revenue=float(row["total_revenue"]),
            open_days_with_sales=int(row["open_days_with_sales"]),
        )
        for row in rows
    ]

    return ProductListResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
        has_more=(offset + len(items)) < total,
    )


def _fetch_sku_header(
    conn: sqlite3.Connection,
    normalized_sku: str,
) -> tuple[str, str | None]:
    """Verify a SKU exists and resolve its Option B representative description."""
    exists_row = conn.execute(
        "SELECT 1 FROM daily_sku_sales WHERE stock_code = ? LIMIT 1",
        (normalized_sku,),
    ).fetchone()
    if exists_row is None:
        raise ProductNotFoundError(normalized_sku)

    desc_row = conn.execute(
        """
        SELECT TRIM(description) AS description
        FROM sales_lines
        WHERE stock_code = ?
          AND mistaken_order = 0
          AND description IS NOT NULL
          AND TRIM(description) != ''
        GROUP BY TRIM(description)
        ORDER BY MAX(invoice_date) DESC, COUNT(*) DESC, TRIM(description) ASC
        LIMIT 1
        """,
        (normalized_sku,),
    ).fetchone()
    description = (
        str(desc_row["description"])
        if desc_row is not None and desc_row["description"] is not None
        else None
    )
    return normalized_sku, description


def fetch_product_sales(
    conn: sqlite3.Connection,
    *,
    sku: str,
    grain: SalesGrain,
    start: dt.date | None = None,
    end: dt.date | None = None,
) -> ProductSalesResponse:
    """Fetch daily (open-day) or weekly (open-week) sales history for one SKU."""
    normalized_sku = sku.strip().upper()
    if not normalized_sku:
        raise ProductNotFoundError(sku)

    try:
        stock_code, description = _fetch_sku_header(conn, normalized_sku)

        if grain == "daily":
            clauses = ["stock_code = ?"]
            params: list[object] = [stock_code]
            if start is not None:
                clauses.append("sale_date >= ?")
                params.append(start.isoformat())
            if end is not None:
                clauses.append("sale_date <= ?")
                params.append(end.isoformat())

            sql = f"""
            SELECT
                sale_date,
                week_start,
                quantity,
                revenue,
                line_count,
                invoice_count
            FROM daily_sku_sales
            WHERE {" AND ".join(clauses)}
            ORDER BY sale_date ASC
            """
            rows = conn.execute(sql, params).fetchall()
            daily_points = [
                DailySalesPoint(
                    date=dt.date.fromisoformat(str(row["sale_date"])),
                    week_start=dt.date.fromisoformat(str(row["week_start"])),
                    quantity=int(row["quantity"]),
                    revenue=float(row["revenue"]),
                    line_count=int(row["line_count"]),
                    invoice_count=int(row["invoice_count"]),
                )
                for row in rows
            ]
            return DailyProductSalesResponse(
                stock_code=stock_code,
                description=description,
                grain="daily",
                start=start,
                end=end,
                points=daily_points,
            )

        # Weekly grain uses interval-overlap filtering so partial boundary weeks
        # (e.g. first week starting Mon 2009-11-30 when start=2009-12-01) match.
        clauses = ["stock_code = ?"]
        params = [stock_code]
        if start is not None:
            clauses.append("week_end >= ?")
            params.append(start.isoformat())
        if end is not None:
            clauses.append("week_start <= ?")
            params.append(end.isoformat())

        sql = f"""
        SELECT
            week_start,
            week_end,
            open_days,
            quantity,
            revenue,
            line_count,
            invoice_count
        FROM weekly_sku_sales
        WHERE {" AND ".join(clauses)}
        ORDER BY week_start ASC
        """
        rows = conn.execute(sql, params).fetchall()
        weekly_points = [
            WeeklySalesPoint(
                week_start=dt.date.fromisoformat(str(row["week_start"])),
                week_end=dt.date.fromisoformat(str(row["week_end"])),
                open_days=int(row["open_days"]),
                quantity=int(row["quantity"]),
                revenue=float(row["revenue"]),
                line_count=int(row["line_count"]),
                invoice_count=int(row["invoice_count"]),
            )
            for row in rows
        ]
        return WeeklyProductSalesResponse(
            stock_code=stock_code,
            description=description,
            grain="weekly",
            start=start,
            end=end,
            points=weekly_points,
        )
    except ProductNotFoundError:
        raise
    except sqlite3.Error as exc:
        raise DatabaseUnavailableError(
            f"Product sales query failed for '{normalized_sku}': {exc}"
        ) from exc

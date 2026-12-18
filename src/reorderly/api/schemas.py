"""Pydantic v2 response contracts for the read-only Reorderly API."""

from __future__ import annotations

import datetime as dt
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


class ErrorBody(BaseModel):
    """Machine-readable error payload returned by all error responses."""

    model_config = ConfigDict(extra="forbid")

    code: str
    message: str
    details: list[dict[str, Any]] | None = None


class ErrorResponse(BaseModel):
    """Consistent top-level envelope for 4xx and 5xx API errors."""

    model_config = ConfigDict(extra="forbid")

    error: ErrorBody


class DateRange(BaseModel):
    """First and last cleaned sales dates present in the database."""

    model_config = ConfigDict(extra="forbid")

    first_sale_date: dt.date | None
    last_sale_date: dt.date | None


class HealthResponse(BaseModel):
    """Readiness payload returned by `GET /health`."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]
    db_available: bool
    data_date_range: DateRange


class ProductSummary(BaseModel):
    """Catalog summary for a single normalized SKU."""

    model_config = ConfigDict(extra="forbid")

    stock_code: str
    description: str | None
    first_sale_date: dt.date
    last_sale_date: dt.date
    total_units: int
    total_revenue: float
    open_days_with_sales: int


class ProductListResponse(BaseModel):
    """Paginated response returned by `GET /products`."""

    model_config = ConfigDict(extra="forbid")

    items: list[ProductSummary]
    total: int
    limit: int
    offset: int
    has_more: bool


SalesGrain = Literal["daily", "weekly"]


class DailySalesPoint(BaseModel):
    """One open-day observation for a SKU (closed days are omitted, not zeroed)."""

    model_config = ConfigDict(extra="forbid")

    date: dt.date
    week_start: dt.date
    quantity: int
    revenue: float
    line_count: int
    invoice_count: int


class WeeklySalesPoint(BaseModel):
    """One Mon-Sun open-week observation for a SKU, carrying `open_days`."""

    model_config = ConfigDict(extra="forbid")

    week_start: dt.date
    week_end: dt.date
    open_days: int
    quantity: int
    revenue: float
    line_count: int
    invoice_count: int


class DailyProductSalesResponse(BaseModel):
    """Daily open-day sales history returned by `GET /products/{sku}/sales`."""

    model_config = ConfigDict(extra="forbid")

    stock_code: str
    description: str | None
    grain: Literal["daily"]
    start: dt.date | None
    end: dt.date | None
    points: list[DailySalesPoint]


class WeeklyProductSalesResponse(BaseModel):
    """Weekly open-week sales history returned by `GET /products/{sku}/sales`."""

    model_config = ConfigDict(extra="forbid")

    stock_code: str
    description: str | None
    grain: Literal["weekly"]
    start: dt.date | None
    end: dt.date | None
    points: list[WeeklySalesPoint]


ProductSalesResponse = DailyProductSalesResponse | WeeklyProductSalesResponse

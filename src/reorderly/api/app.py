"""FastAPI application factory for the read-only Reorderly core API."""

from __future__ import annotations

import datetime as dt
import sqlite3
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Query, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from reorderly import __version__
from reorderly.api.config import ApiSettings, load_settings
from reorderly.api.db import DatabaseUnavailableError, get_db
from reorderly.api.queries import (
    ProductNotFoundError,
    fetch_health_summary,
    fetch_product_sales,
    fetch_products,
)
from reorderly.api.schemas import (
    DailyProductSalesResponse,
    ErrorBody,
    ErrorResponse,
    HealthResponse,
    ProductListResponse,
    ProductSalesResponse,
    SalesGrain,
    WeeklyProductSalesResponse,
)

DEFAULT_PRODUCTS_LIMIT = 50
MAX_PRODUCTS_LIMIT = 200

_HTTP_STATUS_CODES: dict[int, str] = {
    status.HTTP_400_BAD_REQUEST: "bad_request",
    status.HTTP_404_NOT_FOUND: "not_found",
    status.HTTP_405_METHOD_NOT_ALLOWED: "method_not_allowed",
    status.HTTP_422_UNPROCESSABLE_CONTENT: "validation_error",
    status.HTTP_503_SERVICE_UNAVAILABLE: "service_unavailable",
}


def _error_json_response(
    status_code: int,
    *,
    code: str,
    message: str,
    details: list[dict[str, Any]] | None = None,
) -> JSONResponse:
    payload = ErrorResponse(
        error=ErrorBody(code=code, message=message, details=details)
    ).model_dump(exclude_none=True)
    return JSONResponse(status_code=status_code, content=payload)


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    """Create and configure a read-only FastAPI application instance.

    Accepting optional `settings` avoids module-level global state so tests can
    point isolated app instances at temporary synthetic SQLite fixtures while
    `uvicorn reorderly.api.app:create_app --factory` reads environment config.
    """
    resolved_settings = settings if settings is not None else load_settings()

    app = FastAPI(
        title="Reorderly API",
        description=(
            "Read-only JSON API exposing retail product catalog summaries and "
            "calendar-aware daily/weekly sales history."
        ),
        version=__version__,
    )
    app.state.settings = resolved_settings

    @app.exception_handler(DatabaseUnavailableError)
    def handle_database_unavailable(
        _request: Request,
        exc: DatabaseUnavailableError,
    ) -> JSONResponse:
        return _error_json_response(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            code="database_unavailable",
            message=str(exc),
        )

    @app.exception_handler(ProductNotFoundError)
    def handle_product_not_found(
        _request: Request,
        exc: ProductNotFoundError,
    ) -> JSONResponse:
        return _error_json_response(
            status.HTTP_404_NOT_FOUND,
            code="not_found",
            message=str(exc),
        )

    @app.exception_handler(RequestValidationError)
    def handle_validation_error(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        encoded_errors = jsonable_encoder(exc.errors())
        details = encoded_errors if isinstance(encoded_errors, list) else None
        return _error_json_response(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            code="validation_error",
            message="Request validation failed.",
            details=details,
        )

    @app.exception_handler(StarletteHTTPException)
    def handle_http_exception(
        _request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        code = _HTTP_STATUS_CODES.get(exc.status_code, f"http_{exc.status_code}")
        return _error_json_response(
            exc.status_code,
            code=code,
            message=str(exc.detail),
        )

    @app.get(
        "/health",
        response_model=HealthResponse,
        responses={
            status.HTTP_503_SERVICE_UNAVAILABLE: {
                "model": ErrorResponse,
                "description": "Database file is missing, unreadable, or incomplete.",
            }
        },
        summary="Check database availability and data date range",
        tags=["health"],
    )
    def health(
        conn: Annotated[sqlite3.Connection, Depends(get_db)],
    ) -> HealthResponse:
        return fetch_health_summary(conn)

    @app.get(
        "/products",
        response_model=ProductListResponse,
        responses={
            status.HTTP_422_UNPROCESSABLE_CONTENT: {
                "model": ErrorResponse,
                "description": "Invalid pagination or query parameters.",
            },
            status.HTTP_503_SERVICE_UNAVAILABLE: {
                "model": ErrorResponse,
                "description": "Database is missing or unreadable.",
            },
        },
        summary="List SKU summaries with pagination and optional search",
        tags=["products"],
    )
    def list_products(
        conn: Annotated[sqlite3.Connection, Depends(get_db)],
        limit: Annotated[
            int,
            Query(
                ge=1,
                le=MAX_PRODUCTS_LIMIT,
                description=(
                    f"Maximum number of SKUs to return (1-{MAX_PRODUCTS_LIMIT})."
                ),
            ),
        ] = DEFAULT_PRODUCTS_LIMIT,
        offset: Annotated[
            int,
            Query(
                ge=0,
                description="Number of matching SKUs to skip before returning results.",
            ),
        ] = 0,
        q: Annotated[
            str | None,
            Query(
                max_length=100,
                description=(
                    "Optional case-insensitive substring search across stock code "
                    "and representative description."
                ),
            ),
        ] = None,
    ) -> ProductListResponse:
        return fetch_products(conn, limit=limit, offset=offset, search=q)

    @app.get(
        "/products/{sku}/sales",
        response_model=DailyProductSalesResponse | WeeklyProductSalesResponse,
        responses={
            status.HTTP_404_NOT_FOUND: {
                "model": ErrorResponse,
                "description": "Requested SKU was not found in the catalog.",
            },
            status.HTTP_422_UNPROCESSABLE_CONTENT: {
                "model": ErrorResponse,
                "description": (
                    "Invalid date format, start after end, or unsupported grain."
                ),
            },
            status.HTTP_503_SERVICE_UNAVAILABLE: {
                "model": ErrorResponse,
                "description": "Database is missing or unreadable.",
            },
        },
        summary="Fetch daily or weekly sales history for one SKU",
        tags=["products"],
    )
    def get_product_sales(
        sku: str,
        conn: Annotated[sqlite3.Connection, Depends(get_db)],
        grain: Annotated[
            SalesGrain,
            Query(
                description=(
                    "Aggregation grain: 'daily' (open days only; closed days omitted) "
                    "or 'weekly' (Mon-Sun open weeks including open_days)."
                )
            ),
        ] = "daily",
        start: Annotated[
            dt.date | None,
            Query(description="Inclusive start date filter (YYYY-MM-DD)."),
        ] = None,
        end: Annotated[
            dt.date | None,
            Query(description="Inclusive end date filter (YYYY-MM-DD)."),
        ] = None,
    ) -> ProductSalesResponse:
        if start is not None and end is not None and start > end:
            raise RequestValidationError(
                [
                    {
                        "type": "value_error",
                        "loc": ("query", "start"),
                        "msg": "start date must be on or before end date.",
                        "input": start.isoformat(),
                    }
                ]
            )
        return fetch_product_sales(
            conn,
            sku=sku,
            grain=grain,
            start=start,
            end=end,
        )

    return app

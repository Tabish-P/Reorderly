"""Tests for `GET /products/{sku}/sales` and OpenAPI read-only guarantees."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_daily_sales_excludes_closed_days_and_keeps_zero_open_days(
    api_client: TestClient,
) -> None:
    # Lowercase SKU in path normalizes to uppercase "85123A".
    response = api_client.get("/products/85123a/sales")

    assert response.status_code == 200
    payload = response.json()
    assert payload["stock_code"] == "85123A"
    assert payload["description"] == "WHITE HANGING HEART T-LIGHT HOLDER"
    assert payload["grain"] == "daily"
    assert payload["start"] is None
    assert payload["end"] is None

    # Open days in synthetic span 2010-12-20..2011-01-05:
    # Mon-Thu Dec 20-23 (4 days) + Tue-Wed Jan 4-5 (2 days) = 6 open days.
    # Closed holiday/Saturday dates Dec 24..Jan 3 MUST NOT appear as fake zeros.
    dates = [pt["date"] for pt in payload["points"]]
    assert dates == [
        "2010-12-20",
        "2010-12-21",
        "2010-12-22",
        "2010-12-23",
        "2011-01-04",
        "2011-01-05",
    ]

    # Open days without sales for 85123A (Dec 22, Dec 23, Jan 4) carry genuine 0s.
    by_date = {pt["date"]: pt for pt in payload["points"]}
    assert by_date["2010-12-20"]["quantity"] == 10
    assert by_date["2010-12-21"]["quantity"] == 5
    assert by_date["2010-12-22"]["quantity"] == 0
    assert by_date["2010-12-22"]["line_count"] == 0
    assert by_date["2011-01-05"]["quantity"] == 12
    assert by_date["2011-01-05"]["revenue"] == 30.0


def test_weekly_sales_exposes_open_days_and_skips_fully_closed_weeks(
    api_client: TestClient,
) -> None:
    response = api_client.get("/products/85123A/sales", params={"grain": "weekly"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["stock_code"] == "85123A"
    assert payload["grain"] == "weekly"

    # Fully closed week 2010-12-27..2011-01-02 is skipped (non-consecutive weeks).
    assert payload["points"] == [
        {
            "week_start": "2010-12-20",
            "week_end": "2010-12-26",
            "open_days": 4,
            "quantity": 15,
            "revenue": 37.5,
            "line_count": 2,
            "invoice_count": 2,
        },
        {
            "week_start": "2011-01-03",
            "week_end": "2011-01-09",
            "open_days": 2,
            "quantity": 12,
            "revenue": 30.0,
            "line_count": 1,
            "invoice_count": 1,
        },
    ]


def test_sales_date_filters_for_daily_and_weekly(api_client: TestClient) -> None:
    # Daily filter inclusive on both bounds.
    daily = api_client.get(
        "/products/85123A/sales",
        params={"grain": "daily", "start": "2010-12-21", "end": "2011-01-04"},
    )
    assert daily.status_code == 200
    assert [pt["date"] for pt in daily.json()["points"]] == [
        "2010-12-21",
        "2010-12-22",
        "2010-12-23",
        "2011-01-04",
    ]
    assert daily.json()["start"] == "2010-12-21"
    assert daily.json()["end"] == "2011-01-04"

    # Weekly overlap filter includes a partial week when start falls mid-week.
    weekly = api_client.get(
        "/products/85123A/sales",
        params={"grain": "weekly", "start": "2010-12-23", "end": "2010-12-25"},
    )
    assert weekly.status_code == 200
    assert [pt["week_start"] for pt in weekly.json()["points"]] == ["2010-12-20"]


def test_sales_empty_window_returns_200_with_empty_points(
    api_client: TestClient,
) -> None:
    # Known SKU queried during the fully closed holiday week returns 200 [].
    closed_week = api_client.get(
        "/products/85123A/sales",
        params={"grain": "daily", "start": "2010-12-27", "end": "2011-01-02"},
    )
    assert closed_week.status_code == 200
    assert closed_week.json()["points"] == []

    # Known SKU queried after dataset end_date returns 200 [] for weekly too.
    future_range = api_client.get(
        "/products/85123A/sales",
        params={"grain": "weekly", "start": "2020-01-01", "end": "2020-12-31"},
    )
    assert future_range.status_code == 200
    assert future_range.json()["points"] == []


def test_sales_unknown_sku_returns_404(api_client: TestClient) -> None:
    response = api_client.get("/products/DOES_NOT_EXIST/sales")

    assert response.status_code == 404
    assert response.json() == {
        "error": {
            "code": "not_found",
            "message": "Product 'DOES_NOT_EXIST' not found.",
        }
    }


def test_sales_validation_errors_return_422(api_client: TestClient) -> None:
    for bad_params in (
        {"grain": "monthly"},
        {"start": "not-a-date"},
        {"end": "2010-99-99"},
        {"start": "2011-01-05", "end": "2010-12-20"},
    ):
        response = api_client.get("/products/85123A/sales", params=bad_params)
        assert response.status_code == 422, f"Expected 422 for {bad_params}"
        body = response.json()
        assert body["error"]["code"] == "validation_error"
        assert isinstance(body["error"]["details"], list)


def test_openapi_docs_list_all_endpoints_and_expose_zero_write_methods(
    api_client: TestClient,
) -> None:
    docs_response = api_client.get("/docs")
    assert docs_response.status_code == 200
    assert "swagger-ui" in docs_response.text.lower()

    spec_response = api_client.get("/openapi.json")
    assert spec_response.status_code == 200
    paths = spec_response.json()["paths"]

    assert set(paths.keys()) == {
        "/health",
        "/products",
        "/products/{sku}/sales",
    }

    forbidden_methods = {"post", "put", "patch", "delete"}
    for path, operations in paths.items():
        methods = {m.lower() for m in operations}
        assert methods == {"get"}, f"Unexpected methods on {path}: {methods}"
        assert methods.isdisjoint(forbidden_methods)

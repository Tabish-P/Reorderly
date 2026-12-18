"""Tests for `GET /products`."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from conftest import SyntheticSaleRow, build_synthetic_api_db
from reorderly.api.app import create_app
from reorderly.api.config import ApiSettings


def test_list_products_returns_summaries_with_representative_descriptions(
    api_client: TestClient,
) -> None:
    response = api_client.get("/products")

    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == 4
    assert payload["limit"] == 50
    assert payload["offset"] == 0
    assert payload["has_more"] is False

    # Ordered deterministically by total_units DESC, stock_code ASC.
    assert [item["stock_code"] for item in payload["items"]] == [
        "85123A",
        "99001",
        "20685",
        "22423",
    ]

    # Option B picks the most recent trimmed description over the older mode.
    heart = payload["items"][0]
    assert heart == {
        "stock_code": "85123A",
        "description": "WHITE HANGING HEART T-LIGHT HOLDER",
        "first_sale_date": "2010-12-20",
        "last_sale_date": "2011-01-05",
        "total_units": 27,
        "total_revenue": 67.5,
        "open_days_with_sales": 3,
    }

    # Same latest timestamp breaks ties by frequency DESC.
    doormat = payload["items"][2]
    assert doormat["description"] == "DOORMAT RED RETROSPOT"
    assert doormat["total_units"] == 7
    assert doormat["open_days_with_sales"] == 1


def test_list_products_pagination_and_out_of_range_offset(
    api_client: TestClient,
) -> None:
    page1 = api_client.get("/products", params={"limit": 2, "offset": 0})
    assert page1.status_code == 200
    p1 = page1.json()
    assert [item["stock_code"] for item in p1["items"]] == ["85123A", "99001"]
    assert p1["total"] == 4
    assert p1["limit"] == 2
    assert p1["offset"] == 0
    assert p1["has_more"] is True

    page2 = api_client.get("/products", params={"limit": 2, "offset": 2})
    assert page2.status_code == 200
    p2 = page2.json()
    assert [item["stock_code"] for item in p2["items"]] == ["20685", "22423"]
    assert p2["total"] == 4
    assert p2["has_more"] is False

    # Offset beyond total returns 200 with empty list while preserving true total.
    past_end = api_client.get("/products", params={"limit": 2, "offset": 10})
    assert past_end.status_code == 200
    p3 = past_end.json()
    assert p3["items"] == []
    assert p3["total"] == 4
    assert p3["has_more"] is False


def test_list_products_stable_tie_break_on_equal_units(tmp_path: Path) -> None:
    db_path = build_synthetic_api_db(
        tmp_path / "ties.db",
        rows=(
            SyntheticSaleRow("500001", "SKU_B", "Beta", 10, "2010-12-20 09:00:00", 1.0),
            SyntheticSaleRow(
                "500002", "SKU_A", "Alpha", 10, "2010-12-20 09:00:00", 1.0
            ),
            SyntheticSaleRow(
                "500003", "SKU_C", "Gamma", 10, "2010-12-20 09:00:00", 1.0
            ),
        ),
    )
    client = TestClient(create_app(ApiSettings(db_path=db_path)))

    response = client.get("/products")
    assert response.status_code == 200
    assert [item["stock_code"] for item in response.json()["items"]] == [
        "SKU_A",
        "SKU_B",
        "SKU_C",
    ]


def test_list_products_search_by_code_description_and_wildcards(
    api_client: TestClient,
) -> None:
    # Case-insensitive match on description.
    by_desc = api_client.get("/products", params={"q": "tea mug"})
    assert by_desc.status_code == 200
    assert [item["stock_code"] for item in by_desc.json()["items"]] == ["99001"]
    assert by_desc.json()["total"] == 1

    # Case-insensitive match on stock_code.
    by_code = api_client.get("/products", params={"q": "85123a"})
    assert by_code.status_code == 200
    assert [item["stock_code"] for item in by_code.json()["items"]] == ["85123A"]

    # Blank/whitespace q is ignored and returns the full catalog.
    blank_q = api_client.get("/products", params={"q": "   "})
    assert blank_q.status_code == 200
    assert blank_q.json()["total"] == 4

    # Literal SQL LIKE wildcards must not act as wildcards.
    wildcard_q = api_client.get("/products", params={"q": "%"})
    assert wildcard_q.status_code == 200
    assert wildcard_q.json()["items"] == []
    assert wildcard_q.json()["total"] == 0


def test_list_products_empty_search_and_empty_db_return_200(
    api_client: TestClient,
    empty_schema_db_path: Path,
) -> None:
    no_match = api_client.get("/products", params={"q": "NONEXISTENT_PRODUCT"})
    assert no_match.status_code == 200
    assert no_match.json() == {
        "items": [],
        "total": 0,
        "limit": 50,
        "offset": 0,
        "has_more": False,
    }

    empty_client = TestClient(create_app(ApiSettings(db_path=empty_schema_db_path)))
    empty_resp = empty_client.get("/products")
    assert empty_resp.status_code == 200
    assert empty_resp.json()["items"] == []
    assert empty_resp.json()["total"] == 0


def test_list_products_validation_errors_return_422(api_client: TestClient) -> None:
    for bad_params in (
        {"limit": 0},
        {"limit": -1},
        {"limit": 201},
        {"offset": -1},
        {"limit": "not-an-int"},
    ):
        response = api_client.get("/products", params=bad_params)
        assert response.status_code == 422, f"Expected 422 for {bad_params}"
        body = response.json()
        assert body["error"]["code"] == "validation_error"
        assert isinstance(body["error"]["details"], list)

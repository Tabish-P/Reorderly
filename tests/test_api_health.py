"""Tests for `GET /health`."""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from reorderly.api.app import create_app
from reorderly.api.config import ApiSettings


def test_health_returns_ok_and_date_range(api_client: TestClient) -> None:
    response = api_client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "db_available": True,
        "data_date_range": {
            "first_sale_date": "2010-12-20",
            "last_sale_date": "2011-01-05",
        },
    }


def test_health_handles_empty_valid_database(empty_schema_db_path: Path) -> None:
    client = TestClient(create_app(ApiSettings(db_path=empty_schema_db_path)))

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "db_available": True,
        "data_date_range": {
            "first_sale_date": None,
            "last_sale_date": None,
        },
    }


def test_health_returns_503_when_db_file_missing(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.db"
    client = TestClient(create_app(ApiSettings(db_path=missing_path)))

    response = client.get("/health")

    assert response.status_code == 503
    body = response.json()
    assert body["error"]["code"] == "database_unavailable"
    assert "not found" in body["error"]["message"].lower()


def test_health_returns_503_when_db_file_corrupt(tmp_path: Path) -> None:
    corrupt_path = tmp_path / "corrupt.db"
    corrupt_path.write_text("not a sqlite database", encoding="utf-8")
    client = TestClient(create_app(ApiSettings(db_path=corrupt_path)))

    response = client.get("/health")

    assert response.status_code == 503
    body = response.json()
    assert body["error"]["code"] == "database_unavailable"
    assert "unreadable" in body["error"]["message"].lower()


def test_health_returns_503_when_required_tables_missing(tmp_path: Path) -> None:
    incomplete_path = tmp_path / "incomplete.db"
    with contextlib.closing(sqlite3.connect(incomplete_path)) as conn, conn:
        conn.execute("CREATE TABLE raw_lines (id INTEGER PRIMARY KEY)")

    client = TestClient(create_app(ApiSettings(db_path=incomplete_path)))

    response = client.get("/health")

    assert response.status_code == 503
    body = response.json()
    assert body["error"]["code"] == "database_unavailable"
    assert "missing required tables" in body["error"]["message"].lower()
    assert "sales_lines" in body["error"]["message"]


def test_health_rejects_write_methods_with_405(api_client: TestClient) -> None:
    response = api_client.post("/health")

    assert response.status_code == 405
    assert response.json() == {
        "error": {
            "code": "method_not_allowed",
            "message": "Method Not Allowed",
        }
    }

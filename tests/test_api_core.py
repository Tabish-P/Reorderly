"""Tests for API configuration, read-only SQLite access, and app factory."""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from reorderly.api.app import create_app
from reorderly.api.config import (
    DB_PATH_ENV_VAR,
    DEFAULT_DB_PATH,
    ApiSettings,
    load_settings,
)
from reorderly.api.db import DatabaseUnavailableError, open_readonly_connection


def _create_minimal_db(db_path: Path) -> Path:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("INSERT INTO items (id, name) VALUES (1, 'sample')")
    return db_path


def test_load_settings_defaults_and_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
    assert load_settings() == ApiSettings(db_path=DEFAULT_DB_PATH)

    monkeypatch.setenv(DB_PATH_ENV_VAR, "   ")
    assert load_settings() == ApiSettings(db_path=DEFAULT_DB_PATH)

    monkeypatch.setenv(DB_PATH_ENV_VAR, "/tmp/custom.db")
    assert load_settings() == ApiSettings(db_path=Path("/tmp/custom.db"))


def test_open_readonly_connection_reads_but_blocks_writes(tmp_path: Path) -> None:
    db_path = _create_minimal_db(tmp_path / "fixture.db")

    conn = open_readonly_connection(db_path)
    with contextlib.closing(conn):
        row = conn.execute("SELECT id, name FROM items").fetchone()
        assert row is not None
        assert row["id"] == 1
        assert row["name"] == "sample"

        with pytest.raises(sqlite3.OperationalError):
            conn.execute("INSERT INTO items (id, name) VALUES (2, 'blocked')")

        with pytest.raises(sqlite3.OperationalError):
            conn.execute("CREATE TABLE sneaky (x INTEGER)")


def test_open_readonly_connection_handles_spaces_in_path(tmp_path: Path) -> None:
    db_path = _create_minimal_db(tmp_path / "dir with spaces" / "my db.sqlite")

    conn = open_readonly_connection(db_path)
    with contextlib.closing(conn):
        row = conn.execute("SELECT COUNT(*) AS n FROM items").fetchone()
        assert row is not None
        assert row["n"] == 1


def test_open_readonly_connection_rejects_missing_dir_or_corrupt_file(
    tmp_path: Path,
) -> None:
    with pytest.raises(DatabaseUnavailableError, match="not found"):
        open_readonly_connection(tmp_path / "missing.db")

    with pytest.raises(DatabaseUnavailableError, match="not a file"):
        open_readonly_connection(tmp_path)

    corrupt = tmp_path / "corrupt.db"
    corrupt.write_text("definitely not a sqlite database", encoding="utf-8")
    with pytest.raises(DatabaseUnavailableError, match="unreadable"):
        open_readonly_connection(corrupt)


def test_create_app_isolates_settings_and_uses_uniform_error_envelope(
    tmp_path: Path,
) -> None:
    app_a = create_app(ApiSettings(db_path=tmp_path / "a.db"))
    app_b = create_app(ApiSettings(db_path=tmp_path / "b.db"))
    assert app_a.state.settings.db_path == tmp_path / "a.db"
    assert app_b.state.settings.db_path == tmp_path / "b.db"

    client = TestClient(app_a)
    response = client.get("/does-not-exist")
    assert response.status_code == 404
    assert response.json() == {
        "error": {
            "code": "not_found",
            "message": "Not Found",
        }
    }

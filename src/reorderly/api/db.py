"""Read-only SQLite connection helpers and FastAPI dependencies."""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated

from fastapi import Depends, Request

from reorderly.api.config import ApiSettings


class DatabaseUnavailableError(RuntimeError):
    """Raised when the configured SQLite database is missing or unreadable."""


def build_readonly_uri(db_path: Path) -> str:
    """Convert a filesystem path into a read-only SQLite file URI."""
    return f"{db_path.resolve().as_uri()}?mode=ro"


def open_readonly_connection(db_path: Path) -> sqlite3.Connection:
    """Open SQLite strictly in read-only mode and verify the file is readable.

    Enforces read-only access at two layers:
    1. SQLite URI `?mode=ro` prevents creating files or acquiring write locks.
    2. `PRAGMA query_only = ON` rejects any write statement inside SQLite itself.

    `check_same_thread=False` is safe here because each HTTP request gets its own
    short-lived connection that is closed when the request completes, while FastAPI
    may execute the dependency generator and sync route handler on different
    worker threads in its threadpool.
    """
    if not db_path.exists():
        raise DatabaseUnavailableError(f"Database file not found: {db_path}")
    if not db_path.is_file():
        raise DatabaseUnavailableError(f"Database path is not a file: {db_path}")

    uri = build_readonly_uri(db_path)
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        # Force SQLite to read the database header now so corrupt/non-SQLite
        # files fail immediately with DatabaseUnavailableError instead of later.
        conn.execute("PRAGMA schema_version").fetchone()
    except (sqlite3.Error, OSError) as exc:
        if conn is not None:
            conn.close()
        raise DatabaseUnavailableError(
            f"Database is unreadable: {db_path} ({exc})"
        ) from exc

    return conn


def get_settings(request: Request) -> ApiSettings:
    """Retrieve immutable API settings attached to the FastAPI app instance."""
    settings = getattr(request.app.state, "settings", None)
    if not isinstance(settings, ApiSettings):
        raise RuntimeError("FastAPI app was not initialized with ApiSettings.")
    return settings


def get_db(
    settings: Annotated[ApiSettings, Depends(get_settings)],
) -> Iterator[sqlite3.Connection]:
    """FastAPI dependency yielding a per-request read-only SQLite connection."""
    conn = open_readonly_connection(settings.db_path)
    with contextlib.closing(conn):
        yield conn

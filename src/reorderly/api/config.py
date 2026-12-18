"""Configuration for the read-only Reorderly FastAPI application."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DB_PATH_ENV_VAR = "REORDERLY_DB_PATH"
DEFAULT_DB_PATH = Path("data/reorderly.db")


@dataclass(frozen=True)
class ApiSettings:
    """Immutable runtime settings for the read-only API."""

    db_path: Path = DEFAULT_DB_PATH


def load_settings() -> ApiSettings:
    """Build API settings from environment variables with safe defaults."""
    raw_path = os.environ.get(DB_PATH_ENV_VAR, "").strip()
    db_path = Path(raw_path) if raw_path else DEFAULT_DB_PATH
    return ApiSettings(db_path=db_path)

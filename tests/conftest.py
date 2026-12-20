"""Shared synthetic SQLite fixtures for fast, deterministic API tests.

These fixtures build tiny databases using the exact production table DDL and
calendar/aggregate builder from `reorderly.data`, so tests never touch
`data/reorderly.db` or the network and stay in lockstep with the ETL schema.
"""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from reorderly.api.app import create_app
from reorderly.api.config import ApiSettings
from reorderly.data.aggregate import build_aggregates
from reorderly.data.clean import (
    CREATE_SALES_LINES_INDEXES_SQL,
    CREATE_SALES_LINES_SQL,
    INSERT_SALES_LINE_SQL,
)


@dataclass(frozen=True)
class SyntheticSaleRow:
    """One cleaned sales line to seed a synthetic test database."""

    invoice: str
    stock_code: str
    description: str | None
    quantity: int
    invoice_date: str
    price: float
    raw_stock_code: str | None = None
    customer_id: str | None = "12345"
    country: str = "United Kingdom"


DEFAULT_SYNTHETIC_SALES: tuple[SyntheticSaleRow, ...] = (
    # Week 1 (2010-12-20..2010-12-26): Mon-Thu open (4 open days), Fri-Sun closed.
    # SKU 85123A has multiple descriptions: older name appears twice, newer name
    # appears later with surrounding whitespace -> Option B picks trimmed newer name.
    SyntheticSaleRow(
        invoice="500001",
        stock_code="85123A",
        description=" OLD HEART HOLDER ",
        quantity=10,
        invoice_date="2010-12-20 09:00:00",
        price=2.5,
    ),
    SyntheticSaleRow(
        invoice="500002",
        stock_code="85123A",
        description="OLD HEART HOLDER",
        quantity=5,
        invoice_date="2010-12-21 10:00:00",
        price=2.5,
    ),
    # SKU 22423 sells Mon & Thu in Week 1 (so Tue & Wed are open zero-demand days).
    SyntheticSaleRow(
        invoice="500001",
        stock_code="22423",
        description="REGENCY CAKESTAND 3 TIER",
        quantity=3,
        invoice_date="2010-12-20 09:00:00",
        price=12.75,
    ),
    SyntheticSaleRow(
        invoice="500004",
        stock_code="22423",
        description="REGENCY CAKESTAND 3 TIER",
        quantity=2,
        invoice_date="2010-12-23 14:30:00",
        price=12.75,
    ),
    # SKU 20685 tests deterministic tie-breaking on the exact same latest timestamp:
    # "DOORMAT RED RETROSPOT" appears twice at 2010-12-22 11:00:00 vs once for the
    # alternate spelling -> frequency tie-breaker picks "DOORMAT RED RETROSPOT".
    SyntheticSaleRow(
        invoice="500003",
        stock_code="20685",
        description="DOORMAT RED RETROSPOT",
        quantity=4,
        invoice_date="2010-12-22 11:00:00",
        price=7.95,
    ),
    SyntheticSaleRow(
        invoice="500003",
        stock_code="20685",
        description="DOORMAT RED RETROSPOT",
        quantity=2,
        invoice_date="2010-12-22 11:00:00",
        price=7.95,
    ),
    SyntheticSaleRow(
        invoice="500003",
        stock_code="20685",
        description="DOOR MAT RED SPOT",
        quantity=1,
        invoice_date="2010-12-22 11:00:00",
        price=7.95,
    ),
    # Week 2 (2010-12-27..2011-01-02): completely closed holiday shutdown -> skipped.
    # Week 3 (2011-01-03..2011-01-09): Mon 2011-01-03 closed holiday; Tue & Wed open
    # (2 open days before dataset end_date 2011-01-05).
    SyntheticSaleRow(
        invoice="500005",
        stock_code="99001",
        description="Blue Tea Mug",
        quantity=8,
        invoice_date="2011-01-04 08:45:00",
        price=4.0,
    ),
    SyntheticSaleRow(
        invoice="500006",
        stock_code="85123A",
        description="  WHITE HANGING HEART T-LIGHT HOLDER  ",
        quantity=12,
        invoice_date="2011-01-05 16:15:00",
        price=2.5,
    ),
)


def build_synthetic_api_db(
    db_path: Path,
    rows: Sequence[SyntheticSaleRow] = DEFAULT_SYNTHETIC_SALES,
) -> Path:
    """Create a synthetic SQLite DB with cleaned sales and calendar aggregates."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(CREATE_SALES_LINES_SQL)
        for index_sql in CREATE_SALES_LINES_INDEXES_SQL:
            conn.execute(index_sql)

        payload = [
            (
                "Synthetic",
                row_num,
                row.invoice,
                row.stock_code,
                row.raw_stock_code or row.stock_code,
                row.description,
                row.quantity,
                row.invoice_date,
                row.invoice_date[:10],
                row.price,
                round(row.quantity * row.price, 4),
                row.customer_id,
                row.country,
                0,
                None,
                None,
            )
            for row_num, row in enumerate(rows, start=2)
        ]
        if payload:
            conn.executemany(INSERT_SALES_LINE_SQL, payload)

        build_aggregates(conn)

    return db_path


@pytest.fixture
def synthetic_db_path(tmp_path: Path) -> Path:
    """Populated synthetic SQLite DB with closed days, partial & skipped weeks."""
    return build_synthetic_api_db(tmp_path / "synthetic_reorderly.db")


@pytest.fixture
def empty_schema_db_path(tmp_path: Path) -> Path:
    """Valid Reorderly SQLite DB whose tables exist but contain zero rows."""
    return build_synthetic_api_db(tmp_path / "empty_reorderly.db", rows=())


@pytest.fixture
def api_client(synthetic_db_path: Path) -> TestClient:
    """FastAPI TestClient backed by the synthetic read-only SQLite fixture."""
    app = create_app(ApiSettings(db_path=synthetic_db_path))
    return TestClient(app)

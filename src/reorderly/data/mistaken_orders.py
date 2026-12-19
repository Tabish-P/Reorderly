"""Flag mistaken order/cancel pairs on `sales_lines` without dropping rows.

A sale is flagged when a later cancellation by the same customer offsets most of
the order quantity inside the configured time window. Flagged rows stay in
`sales_lines` for audit and are skipped by demand aggregates. `raw_lines` is
read-only for this step.
"""

from __future__ import annotations

import datetime as dt
import sqlite3
from collections import defaultdict
from dataclasses import dataclass

from reorderly.data.clean import BUSINESS_COLUMNS, _normalize_stock_code
from reorderly.data.config import DEFAULT_DATASET_CONFIG, DatasetConfig

RESET_MISTAKEN_ORDER_FLAGS_SQL = """
UPDATE sales_lines
SET mistaken_order = 0,
    matched_cancel_invoice = NULL,
    matched_cancel_date = NULL
"""

FLAG_MISTAKEN_ORDER_SQL = """
UPDATE sales_lines
SET mistaken_order = 1,
    matched_cancel_invoice = ?,
    matched_cancel_date = ?
WHERE source_sheet = ?
  AND source_row = ?
"""


@dataclass(frozen=True)
class MistakenOrderMatch:
    """One sale line paired with the cancellation that reversed it."""

    stock_code: str
    invoice: str
    quantity: int
    customer_id: str
    invoice_date: str
    cancel_invoice: str
    cancel_date: str
    minutes_between: int
    source_sheet: str
    source_row: int
    cancel_source_sheet: str
    cancel_source_row: int


@dataclass(frozen=True)
class MistakenOrderSummary:
    """Audit record of the mistaken-order matching step."""

    applied: bool
    returns_policy: str
    window_minutes: int
    min_offset_ratio: float
    min_quantity: int
    pair_count: int
    units_excluded: int
    matches: tuple[MistakenOrderMatch, ...]

    @property
    def top_matches(self) -> tuple[MistakenOrderMatch, ...]:
        """Return the largest matched orders, then a deterministic key order."""
        return tuple(
            sorted(
                self.matches,
                key=lambda match: (
                    -match.quantity,
                    match.stock_code,
                    match.invoice,
                    match.cancel_invoice,
                    match.source_sheet,
                    match.source_row,
                ),
            )
        )


@dataclass(frozen=True)
class _SaleCandidate:
    source_sheet: str
    source_row: int
    invoice: str
    stock_code: str
    quantity: int
    invoice_date: str
    invoice_dt: dt.datetime
    customer_id: str


@dataclass(frozen=True)
class _CancelCandidate:
    source_sheet: str
    source_row: int
    invoice: str
    stock_code: str
    quantity: int
    invoice_date: str
    invoice_dt: dt.datetime
    customer_id: str


def _parse_invoice_datetime(value: str) -> dt.datetime:
    """Parse the ISO timestamps stored in SQLite (`YYYY-MM-DD HH:MM:SS`)."""
    return dt.datetime.fromisoformat(value)


def _present_customer_id(value: object) -> str | None:
    """Return a usable customer ID, or None when the identity is missing."""
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() == "none":
        return None
    return text


def _load_sale_candidates(
    conn: sqlite3.Connection,
    *,
    min_quantity: int,
) -> dict[tuple[str, str], list[_SaleCandidate]]:
    """Group eligible sale lines by `(stock_code, customer_id)`."""
    grouped: dict[tuple[str, str], list[_SaleCandidate]] = defaultdict(list)
    rows = conn.execute(
        """
        SELECT source_sheet, source_row, invoice, stock_code, quantity,
               invoice_date, customer_id
        FROM sales_lines
        WHERE quantity > 0
        ORDER BY source_sheet, source_row
        """
    ).fetchall()
    for (
        source_sheet,
        source_row,
        invoice,
        stock_code,
        quantity,
        invoice_date,
        customer_id,
    ) in rows:
        customer = _present_customer_id(customer_id)
        qty = int(quantity)
        if customer is None or qty < min_quantity:
            continue
        sale = _SaleCandidate(
            source_sheet=str(source_sheet),
            source_row=int(source_row),
            invoice=str(invoice),
            stock_code=str(stock_code),
            quantity=qty,
            invoice_date=str(invoice_date),
            invoice_dt=_parse_invoice_datetime(str(invoice_date)),
            customer_id=customer,
        )
        grouped[(sale.stock_code, sale.customer_id)].append(sale)
    return grouped


def _load_cancel_candidates(
    conn: sqlite3.Connection,
) -> dict[tuple[str, str], list[_CancelCandidate]]:
    """Load de-duplicated `C`-invoice cancellation lines from `raw_lines`.

    Identical 8-column business rows are collapsed to the first
    `(source_sheet, source_row)` copy so a duplicated cancel cannot match twice.
    """
    grouped: dict[tuple[str, str], list[_CancelCandidate]] = defaultdict(list)
    seen: set[tuple[object, ...]] = set()
    rows = conn.execute(
        """
        SELECT source_sheet, source_row, invoice, stock_code, description,
               quantity, invoice_date, price, customer_id, country
        FROM raw_lines
        ORDER BY source_sheet, source_row
        """
    ).fetchall()
    for (
        source_sheet,
        source_row,
        invoice,
        stock_code,
        description,
        quantity,
        invoice_date,
        price,
        customer_id,
        country,
    ) in rows:
        if invoice is None or invoice_date is None or quantity is None:
            continue
        invoice_text = str(invoice).strip()
        if not invoice_text.upper().startswith("C"):
            continue
        try:
            qty = int(quantity)
        except (TypeError, ValueError):
            continue
        if qty >= 0:
            continue
        customer = _present_customer_id(customer_id)
        sku = _normalize_stock_code(stock_code)
        if customer is None or sku == "":
            continue

        business_values = {
            "invoice": invoice_text,
            "stock_code": None if stock_code is None else str(stock_code),
            "description": None if description is None else str(description),
            "quantity": qty,
            "invoice_date": str(invoice_date),
            "price": price,
            "customer_id": customer,
            "country": None if country is None else str(country),
        }
        business_key = tuple(business_values[column] for column in BUSINESS_COLUMNS)
        if business_key in seen:
            continue
        seen.add(business_key)

        cancel = _CancelCandidate(
            source_sheet=str(source_sheet),
            source_row=int(source_row),
            invoice=invoice_text,
            stock_code=sku,
            quantity=qty,
            invoice_date=str(invoice_date),
            invoice_dt=_parse_invoice_datetime(str(invoice_date)),
            customer_id=customer,
        )
        grouped[(cancel.stock_code, cancel.customer_id)].append(cancel)
    return grouped


def _offset_ratio(order_quantity: int, cancel_quantity: int) -> float:
    """Return the share of the order quantity reversed by the cancellation."""
    return abs(cancel_quantity) / order_quantity


def _choose_nearest_earlier_sale(
    sales: list[_SaleCandidate],
    cancel: _CancelCandidate,
    *,
    window: dt.timedelta,
    min_offset_ratio: float,
    already_matched: set[tuple[str, int]],
) -> _SaleCandidate | None:
    """Pick the nearest unmatched earlier sale that satisfies the pair rule."""
    candidates: list[_SaleCandidate] = []
    for sale in sales:
        sale_key = (sale.source_sheet, sale.source_row)
        if sale_key in already_matched:
            continue
        if sale.invoice_dt >= cancel.invoice_dt:
            continue
        gap = cancel.invoice_dt - sale.invoice_dt
        if gap > window:
            continue
        if _offset_ratio(sale.quantity, cancel.quantity) < min_offset_ratio:
            continue
        candidates.append(sale)
    if not candidates:
        return None
    candidates.sort(
        key=lambda sale: (
            -sale.invoice_dt.timestamp(),
            sale.source_sheet,
            sale.source_row,
        )
    )
    return candidates[0]


def _match_pairs(
    sales_by_key: dict[tuple[str, str], list[_SaleCandidate]],
    cancels_by_key: dict[tuple[str, str], list[_CancelCandidate]],
    *,
    window_minutes: int,
    min_offset_ratio: float,
) -> list[MistakenOrderMatch]:
    """Match cancels to sales independently inside each SKU/customer group."""
    window = dt.timedelta(minutes=window_minutes)
    matches: list[MistakenOrderMatch] = []
    for key in sorted(cancels_by_key):
        sales = sales_by_key.get(key, [])
        if not sales:
            continue
        cancels = sorted(
            cancels_by_key[key],
            key=lambda cancel: (
                cancel.invoice_dt,
                cancel.invoice,
                cancel.source_sheet,
                cancel.source_row,
            ),
        )
        already_matched: set[tuple[str, int]] = set()
        for cancel in cancels:
            chosen = _choose_nearest_earlier_sale(
                sales,
                cancel,
                window=window,
                min_offset_ratio=min_offset_ratio,
                already_matched=already_matched,
            )
            if chosen is None:
                continue
            already_matched.add((chosen.source_sheet, chosen.source_row))
            gap_minutes = int(
                (cancel.invoice_dt - chosen.invoice_dt).total_seconds() // 60
            )
            matches.append(
                MistakenOrderMatch(
                    stock_code=chosen.stock_code,
                    invoice=chosen.invoice,
                    quantity=chosen.quantity,
                    customer_id=chosen.customer_id,
                    invoice_date=chosen.invoice_date,
                    cancel_invoice=cancel.invoice,
                    cancel_date=cancel.invoice_date,
                    minutes_between=gap_minutes,
                    source_sheet=chosen.source_sheet,
                    source_row=chosen.source_row,
                    cancel_source_sheet=cancel.source_sheet,
                    cancel_source_row=cancel.source_row,
                )
            )
    matches.sort(
        key=lambda match: (
            match.invoice_date,
            match.stock_code,
            match.invoice,
            match.source_sheet,
            match.source_row,
        )
    )
    return matches


def flag_mistaken_orders(
    conn: sqlite3.Connection,
    config: DatasetConfig = DEFAULT_DATASET_CONFIG,
) -> MistakenOrderSummary:
    """Flag matched mistaken orders on `sales_lines` and return the audit summary.

    The step is a no-op under `returns_policy="net"`, because those cancellations
    already remain in `sales_lines` and would otherwise be subtracted twice.
    """
    cleaning = config.cleaning
    conn.execute(RESET_MISTAKEN_ORDER_FLAGS_SQL)

    if cleaning.returns_policy != "exclude":
        return MistakenOrderSummary(
            applied=False,
            returns_policy=cleaning.returns_policy,
            window_minutes=cleaning.mistaken_order_window_minutes,
            min_offset_ratio=cleaning.mistaken_order_min_offset_ratio,
            min_quantity=cleaning.mistaken_order_min_quantity,
            pair_count=0,
            units_excluded=0,
            matches=(),
        )

    sales_by_key = _load_sale_candidates(
        conn,
        min_quantity=cleaning.mistaken_order_min_quantity,
    )
    cancels_by_key = _load_cancel_candidates(conn)
    matches = _match_pairs(
        sales_by_key,
        cancels_by_key,
        window_minutes=cleaning.mistaken_order_window_minutes,
        min_offset_ratio=cleaning.mistaken_order_min_offset_ratio,
    )
    conn.executemany(
        FLAG_MISTAKEN_ORDER_SQL,
        [
            (
                match.cancel_invoice,
                match.cancel_date,
                match.source_sheet,
                match.source_row,
            )
            for match in matches
        ],
    )
    return MistakenOrderSummary(
        applied=True,
        returns_policy=cleaning.returns_policy,
        window_minutes=cleaning.mistaken_order_window_minutes,
        min_offset_ratio=cleaning.mistaken_order_min_offset_ratio,
        min_quantity=cleaning.mistaken_order_min_quantity,
        pair_count=len(matches),
        units_excluded=sum(match.quantity for match in matches),
        matches=tuple(matches),
    )

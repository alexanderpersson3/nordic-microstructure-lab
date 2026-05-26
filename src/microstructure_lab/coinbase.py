"""Coinbase L2 book snapshot fetcher.

Uses the public REST endpoint::

    GET https://api.exchange.coinbase.com/products/{product_id}/book?level=2

Level 2 returns aggregated quotes per price level (rather than per-order
queue). No auth required for public market data; rate limit ~10 req/s.

The fetched response maps directly to our :class:`BookSnapshot` model.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Optional

import requests

from .book import BookLevel, BookSnapshot

COINBASE_BOOK_URL = "https://api.exchange.coinbase.com/products/{product_id}/book"
DEFAULT_TIMEOUT_S = 15
DEFAULT_PRODUCT = "BTC-USD"


class CoinbaseError(RuntimeError):
    """Anything that goes wrong talking to Coinbase."""


def _session(user_agent: Optional[str] = None) -> requests.Session:
    s = requests.Session()
    ua = user_agent or os.environ.get(
        "COINBASE_USER_AGENT",
        "nordic-microstructure-lab/0.1 (research)",
    )
    s.headers.update({"User-Agent": ua, "Accept": "application/json"})
    return s


def fetch_book_snapshot(
    product_id: str = DEFAULT_PRODUCT,
    session: Optional[requests.Session] = None,
) -> BookSnapshot:
    """Fetch one L2 snapshot and return it as a :class:`BookSnapshot`.

    Raises :class:`CoinbaseError` on HTTP error or unexpected schema.
    """
    if session is None:
        session = _session()
    url = COINBASE_BOOK_URL.format(product_id=product_id)
    resp = session.get(url, params={"level": 2}, timeout=DEFAULT_TIMEOUT_S)
    if resp.status_code != 200:
        raise CoinbaseError(
            f"Coinbase returned HTTP {resp.status_code} for {product_id}: "
            f"{getattr(resp, 'text', '')[:200]}"
        )
    payload = resp.json()
    if not isinstance(payload, dict) or "bids" not in payload or "asks" not in payload:
        raise CoinbaseError(
            f"Unexpected Coinbase L2 schema for {product_id}: keys={list(payload)}"
        )

    ts = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    return BookSnapshot(
        timestamp=ts,
        product=product_id,
        bids=[_to_level(row) for row in payload["bids"]],
        asks=[_to_level(row) for row in payload["asks"]],
    )


def fetch_book_series(
    product_id: str = DEFAULT_PRODUCT,
    n_snapshots: int = 10,
    interval_seconds: float = 1.0,
    session: Optional[requests.Session] = None,
):
    """Fetch ``n_snapshots`` snapshots ``interval_seconds`` apart.

    Imported lazily by tests / scripts. Politeness: respects rate limit by
    sleeping between requests. For a long capture, prefer the WebSocket
    feed (out of scope for MVP).
    """
    from .book import BookSeries
    if session is None:
        session = _session()
    snaps = []
    for i in range(n_snapshots):
        if i > 0:
            time.sleep(interval_seconds)
        snaps.append(fetch_book_snapshot(product_id, session=session))
    return BookSeries(snapshots=snaps)


def _to_level(row) -> BookLevel:
    """Coinbase L2 rows are ``[price_str, size_str, num_orders_int]``."""
    if not isinstance(row, (list, tuple)) or len(row) < 2:
        raise CoinbaseError(f"Malformed L2 row: {row!r}")
    return BookLevel(price=float(row[0]), size=float(row[1]))

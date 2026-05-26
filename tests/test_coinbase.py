"""Tests for the Coinbase L2 fetcher.

Fast tests stub requests.Session so no network is touched. One slow
test (live integration) is marked ``slow`` and validates against the real
Coinbase endpoint — useful for catching upstream schema drift, skipped
by default.
"""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from microstructure_lab.book import BookSnapshot
from microstructure_lab.coinbase import CoinbaseError, fetch_book_snapshot


def _ok_response(payload: dict) -> Mock:
    return Mock(status_code=200, json=lambda: payload, text="")


def test_fetch_book_snapshot_parses_coinbase_l2_schema():
    payload = {
        "sequence": 1234567,
        "bids": [
            ["50000.50", "0.123", 3],
            ["50000.00", "1.234", 7],
        ],
        "asks": [
            ["50001.00", "0.500", 2],
            ["50001.50", "2.000", 5],
        ],
    }
    session = Mock()
    session.get.return_value = _ok_response(payload)
    snap = fetch_book_snapshot(product_id="BTC-USD", session=session)

    assert isinstance(snap, BookSnapshot)
    assert snap.product == "BTC-USD"
    assert snap.best_bid == 50000.50
    assert snap.best_ask == 50001.00
    assert snap.bids[1].size == 1.234


def test_fetch_book_snapshot_raises_on_http_error():
    session = Mock()
    session.get.return_value = Mock(status_code=429, text="rate-limited", json=lambda: {})
    with pytest.raises(CoinbaseError, match="429"):
        fetch_book_snapshot(product_id="BTC-USD", session=session)


def test_fetch_book_snapshot_raises_on_unexpected_schema():
    session = Mock()
    session.get.return_value = _ok_response({"only_asks": []})
    with pytest.raises(CoinbaseError, match="schema"):
        fetch_book_snapshot(product_id="BTC-USD", session=session)


def test_fetch_book_snapshot_handles_empty_sides():
    payload = {"bids": [], "asks": [["50001.00", "0.5", 1]]}
    session = Mock()
    session.get.return_value = _ok_response(payload)
    snap = fetch_book_snapshot(product_id="BTC-USD", session=session)
    assert snap.best_bid is None
    assert snap.best_ask == 50001.00
    assert snap.mid is None  # one-sided book


def test_fetch_book_snapshot_rejects_malformed_row():
    payload = {"bids": [["50000.00"]], "asks": []}  # missing size
    session = Mock()
    session.get.return_value = _ok_response(payload)
    with pytest.raises(CoinbaseError, match="Malformed"):
        fetch_book_snapshot(product_id="BTC-USD", session=session)


# ---------------------------------------------------------------------------
# Live integration — exercised manually via `pytest -m slow`
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_live_coinbase_btc_usd_returns_plausible_snapshot():
    snap = fetch_book_snapshot(product_id="BTC-USD")
    assert snap.best_bid is not None and snap.best_ask is not None
    assert snap.best_ask > snap.best_bid  # uncrossed
    assert 1000 < snap.best_bid < 1_000_000  # any BTC price ever, sanity bound
    # Should have a meaningful number of levels back
    assert len(snap.bids) >= 5
    assert len(snap.asks) >= 5

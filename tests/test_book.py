"""Tests for the order-book data structures."""

from __future__ import annotations

import pandas as pd
import pytest

from microstructure_lab.book import BookLevel, BookSeries, BookSnapshot


def _snap(bids, asks, timestamp="2026-05-26T15:30:00.000000Z", product="BTC-USD"):
    return BookSnapshot(
        timestamp=timestamp,
        product=product,
        bids=[BookLevel(price=p, size=s) for p, s in bids],
        asks=[BookLevel(price=p, size=s) for p, s in asks],
    )


def test_book_level_rejects_nonpositive_price():
    with pytest.raises(Exception):
        BookLevel(price=0, size=1)
    with pytest.raises(Exception):
        BookLevel(price=-1, size=1)


def test_book_level_rejects_nan_or_inf():
    with pytest.raises(Exception):
        BookLevel(price=float("inf"), size=1)
    with pytest.raises(Exception):
        BookLevel(price=float("nan"), size=1)


def test_snapshot_best_bid_ask_mid_spread():
    s = _snap(bids=[(99, 1), (98, 2)], asks=[(101, 1), (102, 2)])
    assert s.best_bid == 99
    assert s.best_ask == 101
    assert s.mid == 100.0
    assert s.spread == 2.0
    assert s.spread_bps == pytest.approx(200.0)  # 2 / 100 * 10000


def test_snapshot_empty_side_returns_none():
    s = _snap(bids=[], asks=[(100, 1)])
    assert s.best_bid is None
    assert s.mid is None
    assert s.spread is None


def test_snapshot_is_crossed_when_bid_exceeds_ask():
    s = _snap(bids=[(101, 1)], asks=[(100, 1)])
    assert s.is_crossed is True


def test_snapshot_depth_within_band():
    """Sum size across all levels inside ±band of mid."""
    s = _snap(
        bids=[(99.5, 1.0), (99.0, 2.0), (98.0, 3.0)],
        asks=[(100.5, 1.0), (101.0, 2.0), (102.0, 5.0)],
    )
    # mid = 100, ±50bps = ±$0.50; bid_lo=99.5, ask_hi=100.5
    bid_depth, ask_depth = s.depth_within(price_distance_bps=50)
    assert bid_depth == 1.0  # only the level at 99.5
    assert ask_depth == 1.0  # only the level at 100.5
    # Wider band catches more
    bid_depth, ask_depth = s.depth_within(price_distance_bps=200)
    # ±200bps = ±$2; bid_lo=98, ask_hi=102 — all bids + all asks
    assert bid_depth == 6.0
    assert ask_depth == 8.0


def test_snapshot_round_trips_through_json():
    s = _snap(bids=[(99, 1.5)], asks=[(101, 2.5)])
    restored = BookSnapshot.model_validate_json(s.model_dump_json())
    assert restored == s


def test_book_series_iteration_and_indexing():
    a = _snap(bids=[(99, 1)], asks=[(101, 1)], timestamp="2026-05-26T15:30:00.000000Z")
    b = _snap(bids=[(100, 1)], asks=[(102, 1)], timestamp="2026-05-26T15:30:01.000000Z")
    series = BookSeries(snapshots=[a, b])
    assert len(series) == 2
    assert series[0].best_bid == 99
    assert list(series)[1].best_bid == 100


def test_book_series_mid_and_spread_series_are_indexed_by_timestamp():
    a = _snap(bids=[(99, 1)], asks=[(101, 1)], timestamp="2026-05-26T15:30:00.000000Z")
    b = _snap(bids=[(100, 1)], asks=[(102, 1)], timestamp="2026-05-26T15:30:01.000000Z")
    series = BookSeries(snapshots=[a, b])
    mid = series.mid_series()
    spread = series.spread_bps_series()
    assert isinstance(mid.index, pd.DatetimeIndex)
    assert list(mid) == [100.0, 101.0]
    # spread = ask - bid = 2.0 for both; spread_bps = 2/mid * 10000
    # snap a: 2/100*10000 = 200.0; snap b: 2/101*10000 ≈ 198.0198
    assert list(spread) == pytest.approx([200.0, 2 / 101 * 1e4])


def test_empty_series_has_no_product():
    series = BookSeries()
    assert series.product is None
    assert len(series) == 0

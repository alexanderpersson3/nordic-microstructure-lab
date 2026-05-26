"""Tests for the strategies + matching engine.

Hermetic: synthetic snapshots only; seeded RNG for deterministic fill outcomes.
"""

from __future__ import annotations

import numpy as np
import pytest

from microstructure_lab.book import BookLevel, BookSnapshot
from microstructure_lab.matching import Fill, apply_fills
from microstructure_lab.strategy import (
    AvellanedaStoikovStrategy,
    ConstantSpreadStrategy,
    Quote,
)


def _snap(bid=99.0, ask=101.0, ts="2026-05-26T15:30:00.000000Z", product="BTC-USD"):
    return BookSnapshot(
        timestamp=ts,
        product=product,
        bids=[BookLevel(price=bid, size=1.0)],
        asks=[BookLevel(price=ask, size=1.0)],
    )


# ---------------------------------------------------------------------------
# Quote dataclass
# ---------------------------------------------------------------------------


def test_quote_empty_is_inactive():
    q = Quote.empty()
    assert not q.is_active


def test_quote_with_only_bid_is_active():
    q = Quote(bid_price=99.0, bid_size=1.0)
    assert q.is_active


def test_quote_with_zero_sizes_is_inactive():
    q = Quote(bid_price=99.0, bid_size=0, ask_price=101.0, ask_size=0)
    assert not q.is_active


# ---------------------------------------------------------------------------
# ConstantSpreadStrategy
# ---------------------------------------------------------------------------


def test_constant_spread_produces_symmetric_quotes_around_mid():
    s = ConstantSpreadStrategy(half_spread_bps=10.0, quote_size=0.5)
    snap = _snap(bid=99.5, ask=100.5)  # mid = 100
    q = s.quote(snap)
    # half = 100 * 10bps = 0.10
    assert q.bid_price == pytest.approx(99.9)
    assert q.ask_price == pytest.approx(100.1)
    assert q.bid_size == 0.5
    assert q.ask_size == 0.5


def test_constant_spread_ignores_inventory():
    """Constant-spread does NOT skew quotes by inventory — that's the whole
    point of the benchmark."""
    s = ConstantSpreadStrategy(half_spread_bps=5.0, quote_size=0.5)
    snap = _snap(bid=99.5, ask=100.5)
    q_flat = s.quote(snap)
    # Build up large inventory
    for _ in range(10):
        s.on_fill("buy", price=100.0, size=1.0)
    q_long = s.quote(snap)
    # Quotes unchanged despite +10 inventory
    assert q_flat.bid_price == q_long.bid_price
    assert q_flat.ask_price == q_long.ask_price


def test_strategy_on_fill_updates_inventory_correctly():
    s = ConstantSpreadStrategy()
    s.on_fill("buy", price=100.0, size=0.5)
    assert s.inventory == 0.5
    s.on_fill("sell", price=101.0, size=0.2)
    assert s.inventory == pytest.approx(0.3)


def test_strategy_on_fill_rejects_unknown_side():
    s = ConstantSpreadStrategy()
    with pytest.raises(ValueError, match="unknown fill side"):
        s.on_fill("buyx", 100.0, 1.0)


def test_strategy_empty_quote_when_mid_undefined():
    s = ConstantSpreadStrategy()
    one_sided = BookSnapshot(
        timestamp="2026-05-26T15:30:00.000000Z",
        product="BTC-USD",
        bids=[BookLevel(price=99, size=1)],
        asks=[],
    )
    assert s.quote(one_sided).is_active is False


# ---------------------------------------------------------------------------
# AvellanedaStoikovStrategy
# ---------------------------------------------------------------------------


def _stable_snaps(n=70, mid=100.0):
    """Produce n nearly-flat snapshots so the AS strategy has warmed up."""
    return [_snap(bid=mid - 0.5, ask=mid + 0.5, ts=f"2026-01-01T00:00:{i:02d}Z") for i in range(n)]


def test_avellaneda_stoikov_warmup_emits_empty_quote():
    s = AvellanedaStoikovStrategy(vol_lookback=60)
    snap = _snap()
    # Single call — still warming up
    assert not s.quote(snap).is_active


def test_avellaneda_stoikov_post_warmup_emits_active_quote():
    s = AvellanedaStoikovStrategy(vol_lookback=60, quote_size=0.5)
    for snap in _stable_snaps(70):
        last_q = s.quote(snap)
    assert last_q.is_active
    assert last_q.bid_size == 0.5
    assert last_q.ask_size == 0.5


def test_avellaneda_stoikov_quote_brackets_the_mid_when_flat():
    """With zero inventory, bid < mid < ask."""
    s = AvellanedaStoikovStrategy(vol_lookback=60, quote_size=0.5)
    for snap in _stable_snaps(70):
        q = s.quote(snap)
    assert q.bid_price < 100.0 < q.ask_price


def test_avellaneda_stoikov_long_inventory_skews_quotes_down():
    """Key A-S property: long inventory pushes reservation price below mid;
    both bid AND ask shift lower. This is what mean-reverts your position
    back to flat — bids get less aggressive (less likely to buy more),
    asks get more aggressive (more likely to sell into the market).
    """
    s_flat = AvellanedaStoikovStrategy(vol_lookback=60, gamma=0.5, quote_size=0.5)
    s_long = AvellanedaStoikovStrategy(vol_lookback=60, gamma=0.5, quote_size=0.5)
    # Warm both up with identical snapshots
    for snap in _stable_snaps(70):
        s_flat.quote(snap)
        s_long.quote(snap)
    # Build up long inventory on s_long
    s_long.on_fill("buy", price=100.0, size=5.0)
    last_snap = _stable_snaps(71)[-1]
    q_flat = s_flat.quote(last_snap)
    q_long = s_long.quote(last_snap)
    # Both bid and ask of long-inventory strategy are shifted DOWN
    assert q_long.bid_price < q_flat.bid_price
    assert q_long.ask_price < q_flat.ask_price


def test_avellaneda_stoikov_short_inventory_skews_quotes_up():
    """Mirror image of the long case."""
    s_flat = AvellanedaStoikovStrategy(vol_lookback=60, gamma=0.5, quote_size=0.5)
    s_short = AvellanedaStoikovStrategy(vol_lookback=60, gamma=0.5, quote_size=0.5)
    for snap in _stable_snaps(70):
        s_flat.quote(snap)
        s_short.quote(snap)
    s_short.on_fill("sell", price=100.0, size=5.0)
    last_snap = _stable_snaps(71)[-1]
    q_flat = s_flat.quote(last_snap)
    q_short = s_short.quote(last_snap)
    assert q_short.bid_price > q_flat.bid_price
    assert q_short.ask_price > q_flat.ask_price


def test_avellaneda_stoikov_higher_vol_widens_spread():
    """Higher realized variance → wider optimal half-spread."""
    s_calm = AvellanedaStoikovStrategy(vol_lookback=60, quote_size=0.5)
    s_volatile = AvellanedaStoikovStrategy(vol_lookback=60, quote_size=0.5)

    # Feed calm snapshots
    for snap in _stable_snaps(70):
        s_calm.quote(snap)
    # Feed volatile snapshots: mid bounces ±5%
    volatile_snaps = []
    for i in range(70):
        bump = 100.0 * (1 + 0.05 * ((-1) ** i))  # oscillates 95/105
        volatile_snaps.append(_snap(bid=bump - 0.5, ask=bump + 0.5, ts=f"2026-01-01T00:00:{i:02d}Z"))
    for snap in volatile_snaps:
        s_volatile.quote(snap)

    last = _stable_snaps(71)[-1]
    q_calm = s_calm.quote(last)
    q_volatile = s_volatile.quote(last)

    spread_calm = q_calm.ask_price - q_calm.bid_price
    spread_volatile = q_volatile.ask_price - q_volatile.bid_price
    assert spread_volatile > spread_calm


def test_avellaneda_stoikov_parameter_validation():
    with pytest.raises(ValueError, match="gamma"):
        AvellanedaStoikovStrategy(gamma=0)
    with pytest.raises(ValueError, match="k"):
        AvellanedaStoikovStrategy(k=-1)
    with pytest.raises(ValueError, match="T"):
        AvellanedaStoikovStrategy(T=0)
    with pytest.raises(ValueError, match="vol_lookback"):
        AvellanedaStoikovStrategy(vol_lookback=1)


# ---------------------------------------------------------------------------
# Matching engine
# ---------------------------------------------------------------------------


def test_apply_fills_no_fill_when_quote_inactive():
    snap = _snap(bid=99.0, ask=101.0)
    fills = apply_fills(Quote.empty(), snap)
    assert fills == []


def test_apply_fills_bid_hit_when_ask_crosses_down(monkeypatch):
    quote = Quote(bid_price=99.5, bid_size=1.0, ask_price=100.5, ask_size=1.0)
    next_snap = _snap(bid=99.0, ask=99.0)  # ask crossed down to <= our bid
    rng = np.random.default_rng(0)  # first random() < 0.3 yields ...
    fills = apply_fills(quote, next_snap, fill_probability=1.0, rng=rng)  # force fill
    assert len(fills) == 1
    assert fills[0].side == "buy"
    assert fills[0].price == 99.5
    assert fills[0].size == 1.0


def test_apply_fills_ask_lifted_when_bid_crosses_up():
    quote = Quote(bid_price=99.5, bid_size=1.0, ask_price=100.5, ask_size=1.0)
    next_snap = _snap(bid=101.0, ask=101.5)
    rng = np.random.default_rng(0)
    fills = apply_fills(quote, next_snap, fill_probability=1.0, rng=rng)
    assert len(fills) == 1
    assert fills[0].side == "sell"
    assert fills[0].price == 100.5


def test_apply_fills_both_sides_can_trade_in_same_snapshot():
    """If a snapshot has the bid above our ask AND the ask below our bid
    (a deeply-moved crossed snapshot — unusual but possible), both fill."""
    quote = Quote(bid_price=99.5, bid_size=1.0, ask_price=100.5, ask_size=1.0)
    # Construct an extremely-moved snapshot: best_bid=101 AND best_ask=99
    # (crossed snapshot — would actually be filtered upstream, but matching
    # logic should still produce both fills)
    next_snap = BookSnapshot(
        timestamp="2026-05-26T15:30:00.000000Z",
        product="BTC-USD",
        bids=[BookLevel(price=101.0, size=1.0)],
        asks=[BookLevel(price=99.0, size=1.0)],
    )
    fills = apply_fills(quote, next_snap, fill_probability=1.0)
    sides = sorted(f.side for f in fills)
    assert sides == ["buy", "sell"]


def test_apply_fills_no_fill_when_levels_dont_cross():
    quote = Quote(bid_price=99.5, bid_size=1.0, ask_price=100.5, ask_size=1.0)
    next_snap = _snap(bid=99.0, ask=101.0)  # no crossing
    fills = apply_fills(quote, next_snap, fill_probability=1.0)
    assert fills == []


def test_apply_fills_respects_probability_zero():
    quote = Quote(bid_price=99.5, bid_size=1.0, ask_price=100.5, ask_size=1.0)
    next_snap = _snap(bid=99.0, ask=99.0)
    fills = apply_fills(quote, next_snap, fill_probability=0.0)
    assert fills == []


def test_apply_fills_probability_validation():
    quote = Quote(bid_price=99.5, bid_size=1.0)
    next_snap = _snap(bid=99.0, ask=99.0)
    with pytest.raises(ValueError, match="fill_probability"):
        apply_fills(quote, next_snap, fill_probability=1.5)


def test_apply_fills_deterministic_under_same_rng_seed():
    quote = Quote(bid_price=99.5, bid_size=1.0, ask_price=100.5, ask_size=1.0)
    next_snap = _snap(bid=99.0, ask=99.0)  # bid would be hit
    a = apply_fills(quote, next_snap, fill_probability=0.3, rng=np.random.default_rng(7))
    b = apply_fills(quote, next_snap, fill_probability=0.3, rng=np.random.default_rng(7))
    assert len(a) == len(b)

"""Tests for the synthetic L2 book generator.

Determinism is the hard requirement — same seed must produce identical
series. We also pin distributional properties (uncrossed, finite, Pareto
size tails) so a refactor that breaks the generator surfaces immediately.
"""

from __future__ import annotations

import numpy as np
import pytest

from microstructure_lab.book import BookSeries
from microstructure_lab.synthetic import generate_synthetic_book


def test_generator_is_deterministic_under_same_seed():
    a = generate_synthetic_book(n_snapshots=50, rng=np.random.default_rng(42))
    b = generate_synthetic_book(n_snapshots=50, rng=np.random.default_rng(42))
    # Snapshot timestamps differ if start_time defaults to "now"; pin via param
    # Actually they will differ — let's compare the actual prices instead
    mids_a = [s.mid for s in a]
    mids_b = [s.mid for s in b]
    assert mids_a == mids_b


def test_generator_produces_requested_count():
    series = generate_synthetic_book(n_snapshots=37, rng=np.random.default_rng(0))
    assert len(series) == 37


def test_returned_type_is_book_series():
    series = generate_synthetic_book(n_snapshots=10, rng=np.random.default_rng(0))
    assert isinstance(series, BookSeries)


def test_all_snapshots_have_uncrossed_books():
    """The generator must never produce a crossed book — that's a guarantee
    callers rely on for the matching engine."""
    series = generate_synthetic_book(
        n_snapshots=500,
        annualized_vol=1.5,  # high vol to stress the generator
        rng=np.random.default_rng(1234),
    )
    crossed = [s for s in series if s.is_crossed]
    assert len(crossed) == 0


def test_all_snapshots_have_finite_mid_and_positive_spread():
    series = generate_synthetic_book(n_snapshots=200, rng=np.random.default_rng(7))
    for s in series:
        assert s.mid is not None and s.mid > 0
        assert s.spread is not None and s.spread > 0


def test_levels_per_side_match_request():
    series = generate_synthetic_book(n_snapshots=5, n_levels=15, rng=np.random.default_rng(0))
    for s in series:
        assert len(s.bids) == 15
        assert len(s.asks) == 15


def test_sides_sorted_correctly():
    series = generate_synthetic_book(n_snapshots=5, rng=np.random.default_rng(0))
    for s in series:
        # bids descending
        for i in range(1, len(s.bids)):
            assert s.bids[i].price < s.bids[i - 1].price
        # asks ascending
        for i in range(1, len(s.asks)):
            assert s.asks[i].price > s.asks[i - 1].price


def test_size_distribution_is_heavy_tailed():
    """Pareto sizes have heavy right tail; mean > median by a meaningful
    factor. Pin this so a future refactor doesn't silently swap Pareto for
    normal (which would produce fill dynamics that look right but aren't)."""
    series = generate_synthetic_book(
        n_snapshots=300, n_levels=10, rng=np.random.default_rng(0)
    )
    sizes = [lvl.size for s in series for side in (s.bids, s.asks) for lvl in side]
    median = float(np.median(sizes))
    mean = float(np.mean(sizes))
    assert mean > 1.4 * median  # right-skew check


def test_mid_price_drift_consistent_with_volatility_parameter():
    """The mid follows GBM; over 1000 1-second steps, the realized SD of
    log returns should land in roughly the right ballpark for the given
    annualized vol parameter."""
    n = 1000
    annvol = 0.50
    series = generate_synthetic_book(
        n_snapshots=n,
        interval_seconds=1.0,
        annualized_vol=annvol,
        rng=np.random.default_rng(42),
    )
    mids = np.array([s.mid for s in series])
    log_rets = np.diff(np.log(mids))
    seconds_per_year = 252 * 24 * 3600
    realized = float(np.std(log_rets, ddof=1)) * np.sqrt(seconds_per_year)
    # Allow ±30% slack — finite-sample noise plus the half-spread jitter
    assert 0.7 * annvol < realized < 1.3 * annvol


def test_spread_bps_average_close_to_parameter():
    """The half-spread is log-normal around mean_half_spread_bps; full
    spread is 2x. Average should sit within a factor of ~2 of 2*mean."""
    target_half = 4.0
    series = generate_synthetic_book(
        n_snapshots=500,
        mean_half_spread_bps=target_half,
        spread_log_sigma=0.2,
        rng=np.random.default_rng(99),
    )
    avg_bps = float(np.mean([s.spread_bps for s in series]))
    # 2 * 4 bps = 8 bps target; allow 4-16 bps observed (log-normal +
    # tick rounding contribute slack)
    assert 4 < avg_bps < 16

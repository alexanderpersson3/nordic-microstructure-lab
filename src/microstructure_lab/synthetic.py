"""Synthetic limit-order-book generator.

Used for hermetic tests and offline demos. Models:

* **Mid price**: geometric Brownian motion (lognormal returns) with a
  configurable volatility per step.
* **Spread**: half-spread sampled from a log-normal around a configurable
  mean (so spread is positive and right-skewed, matching real markets).
* **Depth per level**: sizes drawn from a Pareto distribution (heavy-tailed,
  characteristic of real L2 books — most levels small, occasional large).

Determinism: every call takes an explicit ``rng`` (``numpy.random.Generator``)
so the same seed produces the same series. Backtests against this generator
are exactly reproducible.

What this is NOT: a microfounded order-flow model. Cont/Stoikov/Talreja
(2010) is the right reference for that, and it's the v2 enhancement. For
testing strategy logic and producing demo equity curves, this is
sufficient.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import List, Optional

import numpy as np

from .book import BookLevel, BookSeries, BookSnapshot

DEFAULT_N_LEVELS = 10
DEFAULT_TICK_SIZE = 0.01  # 1 cent for USD pairs


def generate_synthetic_book(
    product: str = "BTC-USD",
    n_snapshots: int = 100,
    interval_seconds: float = 1.0,
    start_mid: float = 50_000.0,
    annualized_vol: float = 0.6,
    mean_half_spread_bps: float = 3.0,
    spread_log_sigma: float = 0.3,
    n_levels: int = DEFAULT_N_LEVELS,
    pareto_alpha: float = 1.5,
    typical_level_size: float = 0.5,
    tick_size: float = DEFAULT_TICK_SIZE,
    start_time: Optional[datetime] = None,
    rng: Optional[np.random.Generator] = None,
) -> BookSeries:
    """Generate a synthetic :class:`BookSeries`.

    Parameters
    ----------
    product : str
        Label only; doesn't affect dynamics.
    n_snapshots : int
        How many snapshots to produce.
    interval_seconds : float
        Time delta between successive snapshots.
    start_mid : float
        Initial mid price.
    annualized_vol : float
        Annualized volatility (Σ); per-step σ derived assuming 252×24×3600
        seconds per year.
    mean_half_spread_bps : float
        Geometric mean of the half-spread in bps.
    spread_log_sigma : float
        Log-normal σ for the half-spread (controls spread variability).
    n_levels : int
        Levels per side.
    pareto_alpha : float
        Shape parameter for the Pareto size distribution (smaller = heavier
        tail; 1.5 is typical for liquid crypto books).
    typical_level_size : float
        Scale for the size distribution in base units (BTC).
    tick_size : float
        Round prices to this grid.
    start_time : datetime, optional
        Timezone-aware start timestamp; defaults to UTC now.
    rng : np.random.Generator, optional
        Seeded RNG for reproducibility. Pass ``np.random.default_rng(seed)``.
    """
    if rng is None:
        rng = np.random.default_rng()
    if start_time is None:
        start_time = datetime.now(tz=timezone.utc)

    # Per-step σ from annualized
    seconds_per_year = 252 * 24 * 3600
    per_step_sigma = annualized_vol * np.sqrt(interval_seconds / seconds_per_year)

    # Mid-price as geometric BM
    log_returns = rng.normal(0, per_step_sigma, n_snapshots)
    mid_series = start_mid * np.exp(np.cumsum(log_returns))

    snapshots: List[BookSnapshot] = []
    for i in range(n_snapshots):
        mid = float(mid_series[i])
        ts = (start_time + timedelta(seconds=i * interval_seconds)).strftime(
            "%Y-%m-%dT%H:%M:%S.%fZ"
        )
        half_spread = (mean_half_spread_bps / 1e4) * mid * rng.lognormal(0, spread_log_sigma)
        best_bid = _round_to_tick(mid - half_spread, tick_size)
        best_ask = _round_to_tick(mid + half_spread, tick_size)
        if best_bid >= best_ask:
            # Push the asks just above bid to keep the book uncrossed
            best_ask = best_bid + tick_size

        bids = _build_side(best_bid, n_levels, tick_size, pareto_alpha, typical_level_size, side="bid", rng=rng)
        asks = _build_side(best_ask, n_levels, tick_size, pareto_alpha, typical_level_size, side="ask", rng=rng)

        snapshots.append(BookSnapshot(timestamp=ts, product=product, bids=bids, asks=asks))

    return BookSeries(snapshots=snapshots)


def _round_to_tick(price: float, tick_size: float) -> float:
    return round(round(price / tick_size) * tick_size, 10)


def _build_side(
    best_price: float,
    n_levels: int,
    tick_size: float,
    pareto_alpha: float,
    typical_size: float,
    side: str,
    rng: np.random.Generator,
) -> List[BookLevel]:
    """Build one side of the book with Pareto-distributed sizes.

    Level spacing follows a small geometric progression (~1 tick at top of
    book, growing slightly with depth) — real books are thinner deep.
    """
    levels = []
    # Spacing: 1, 2, 3, ... ticks (slightly thinning depth)
    cum_offset = 0
    for i in range(n_levels):
        cum_offset += 1 + i // 3  # 1, 1, 1, 2, 2, 2, 3, 3, 3, 4 ticks ...
        offset = cum_offset * tick_size
        if side == "bid":
            price = _round_to_tick(best_price - offset + tick_size, tick_size)
        else:
            price = _round_to_tick(best_price + offset - tick_size, tick_size)
        # Pareto-distributed size: scale so the mean is ~typical_size
        size = float(rng.pareto(pareto_alpha)) * typical_size + 0.01
        levels.append(BookLevel(price=price, size=size))
    # Sort bids descending by price; asks ascending
    levels.sort(key=lambda b: b.price, reverse=(side == "bid"))
    return levels

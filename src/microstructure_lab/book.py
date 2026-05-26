"""Limit-order-book data structures.

A :class:`BookSnapshot` is one moment in time: bid and ask levels with
sizes, plus a UTC timestamp. A :class:`BookSeries` is an ordered
sequence of snapshots — the input to the backtester.

The structures are deliberately simple:

* Aggregated L2 only (one row per price level). The MVP doesn't need
  per-order queue position — for Avellaneda–Stoikov style models, the
  inventory + spread state is what matters, not the queue mechanics.
* Sizes in *base currency units* (BTC, not USD). Conversion to USD
  notional happens at the strategy / matching layer.
* Timestamps are ISO-8601 UTC strings on disk, pandas Timestamps in memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import pandas as pd
from pydantic import BaseModel, Field, field_validator


class BookLevel(BaseModel):
    """One price level on one side of the book."""

    price: float = Field(..., gt=0, description="Quoted price")
    size: float = Field(..., ge=0, description="Aggregated size at this level")

    @field_validator("price", "size")
    @classmethod
    def _finite(cls, v: float) -> float:
        # Pydantic accepts inf by default for float; reject explicitly
        if v != v or v in (float("inf"), float("-inf")):
            raise ValueError("price/size must be finite")
        return v


class BookSnapshot(BaseModel):
    """One book snapshot at one timestamp.

    Bids are sorted highest-price-first; asks lowest-price-first. Each
    side is at most ``n_levels`` entries deep. The constructor doesn't
    validate cross-sided arbitrage (best_bid >= best_ask) because real
    feeds occasionally show momentary crossed books at venue boundaries —
    we surface that as a property the strategy can inspect.
    """

    timestamp: str = Field(..., description="ISO-8601 UTC, e.g. '2026-05-26T15:30:00Z'")
    product: str = Field(..., description="e.g. 'BTC-USD'")
    bids: List[BookLevel] = Field(default_factory=list)
    asks: List[BookLevel] = Field(default_factory=list)

    @property
    def best_bid(self) -> Optional[float]:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> Optional[float]:
        return self.asks[0].price if self.asks else None

    @property
    def mid(self) -> Optional[float]:
        if self.best_bid is None or self.best_ask is None:
            return None
        return (self.best_bid + self.best_ask) / 2.0

    @property
    def spread(self) -> Optional[float]:
        if self.best_bid is None or self.best_ask is None:
            return None
        return self.best_ask - self.best_bid

    @property
    def spread_bps(self) -> Optional[float]:
        if self.mid is None or self.spread is None or self.mid == 0:
            return None
        return self.spread / self.mid * 1e4

    @property
    def is_crossed(self) -> bool:
        if self.best_bid is None or self.best_ask is None:
            return False
        return self.best_bid >= self.best_ask

    def depth_within(self, price_distance_bps: float) -> tuple[float, float]:
        """Return (bid_depth, ask_depth) in base units within ``price_distance_bps``
        of the mid. Useful for measuring liquidity available at a quote."""
        if self.mid is None:
            return 0.0, 0.0
        band = self.mid * price_distance_bps / 1e4
        bid_lo = self.mid - band
        ask_hi = self.mid + band
        bid_depth = sum(b.size for b in self.bids if b.price >= bid_lo)
        ask_depth = sum(a.size for a in self.asks if a.price <= ask_hi)
        return bid_depth, ask_depth


@dataclass
class BookSeries:
    """An ordered sequence of book snapshots.

    Not a pydantic model — the underlying snapshots are pydantic, but
    BookSeries is a thin iterator with helper methods that read better
    as a regular Python class.
    """

    snapshots: List[BookSnapshot] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.snapshots)

    def __iter__(self):
        return iter(self.snapshots)

    def __getitem__(self, i):
        return self.snapshots[i]

    @property
    def product(self) -> Optional[str]:
        return self.snapshots[0].product if self.snapshots else None

    def mid_series(self) -> pd.Series:
        """Mid price as a pandas Series indexed by timestamp."""
        idx = pd.to_datetime([s.timestamp for s in self.snapshots], utc=True)
        return pd.Series([s.mid for s in self.snapshots], index=idx, name="mid")

    def spread_bps_series(self) -> pd.Series:
        idx = pd.to_datetime([s.timestamp for s in self.snapshots], utc=True)
        return pd.Series([s.spread_bps for s in self.snapshots], index=idx, name="spread_bps")

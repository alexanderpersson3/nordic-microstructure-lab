"""Quoting strategies — Avellaneda-Stoikov + a constant-spread benchmark.

Both expose the same surface:

* ``inventory`` — current net base-currency position (positive = long).
* ``quote(snapshot) -> Quote`` — produces a (bid, ask) pair given the
  current book snapshot. Internal state (mid history, etc.) is updated
  inside this call.
* ``on_fill(fill)`` — updates inventory when a fill is reported by the
  matching engine.

Why two strategies: the AvellanedaStoikovStrategy implements the
inventory-aware optimal MM derived in *High-frequency trading in a
limit order book* (Avellaneda & Stoikov, 2008). The
ConstantSpreadStrategy quotes a symmetric ±X bps around the mid with no
inventory awareness — the benchmark the A-S model is supposed to beat.

Without a named benchmark the A-S demo would be just a number; with one,
the value of inventory adjustment becomes measurable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np

from .book import BookSnapshot


@dataclass
class Quote:
    """One quoting decision: a bid + ask pair (either may be None to skip a side)."""

    bid_price: Optional[float] = None
    bid_size: float = 0.0
    ask_price: Optional[float] = None
    ask_size: float = 0.0

    @classmethod
    def empty(cls) -> "Quote":
        return cls()

    @property
    def is_active(self) -> bool:
        return (self.bid_price is not None and self.bid_size > 0) or (
            self.ask_price is not None and self.ask_size > 0
        )


class Strategy(Protocol):
    """Common surface every strategy implements."""

    inventory: float

    def quote(self, snapshot: BookSnapshot) -> Quote:
        ...

    def on_fill(self, side: str, price: float, size: float) -> None:
        ...


# ---------------------------------------------------------------------------
# Constant-spread benchmark
# ---------------------------------------------------------------------------


class ConstantSpreadStrategy:
    """Quotes a symmetric ±half_spread_bps around the mid, ignoring inventory.

    The naive baseline. A pair-trader's "no skill" reference.
    """

    def __init__(self, half_spread_bps: float = 3.0, quote_size: float = 0.01):
        self.half_spread_bps = float(half_spread_bps)
        self.quote_size = float(quote_size)
        self.inventory: float = 0.0

    def quote(self, snapshot: BookSnapshot) -> Quote:
        if snapshot.mid is None:
            return Quote.empty()
        half = snapshot.mid * self.half_spread_bps / 1e4
        return Quote(
            bid_price=snapshot.mid - half,
            bid_size=self.quote_size,
            ask_price=snapshot.mid + half,
            ask_size=self.quote_size,
        )

    def on_fill(self, side: str, price: float, size: float) -> None:
        if side == "buy":
            self.inventory += size
        elif side == "sell":
            self.inventory -= size
        else:
            raise ValueError(f"unknown fill side: {side!r}")


# ---------------------------------------------------------------------------
# Avellaneda-Stoikov
# ---------------------------------------------------------------------------


class AvellanedaStoikovStrategy:
    """Inventory-aware MM per Avellaneda & Stoikov (2008).

    Two key formulas:

    Reservation price (the price you'd be indifferent to having vs. flat):

        r = s − q · γ · σ² · T

    where s = mid, q = inventory, γ = risk-aversion, σ² = mid-return
    variance over the lookback, T = remaining-horizon proxy.

    Optimal full spread (bid-ask gap centered on r):

        spread = γ · σ² · T + (2/γ) · ln(1 + γ/k)

    where k = order-arrival intensity (the rate at which aggressive
    orders sweep through your quotes). The first term penalises spread
    in proportion to risk; the second sets the "minimum spread you
    can afford given how often orders come".

    Half-spread δ = spread / 2; bid = r − δ, ask = r + δ.

    Warmup behaviour: until ``vol_lookback`` mid observations are
    available, we emit empty quotes (no participation).
    """

    def __init__(
        self,
        gamma: float = 0.1,
        k: float = 1.5,
        T: float = 1.0,
        vol_lookback: int = 60,
        quote_size: float = 0.01,
    ):
        if gamma <= 0:
            raise ValueError("gamma must be > 0")
        if k <= 0:
            raise ValueError("k must be > 0")
        if T <= 0:
            raise ValueError("T must be > 0")
        if vol_lookback < 2:
            raise ValueError("vol_lookback must be >= 2")

        self.gamma = float(gamma)
        self.k = float(k)
        self.T = float(T)
        self.vol_lookback = int(vol_lookback)
        self.quote_size = float(quote_size)
        self.inventory: float = 0.0
        self._mid_history: list[float] = []

    def quote(self, snapshot: BookSnapshot) -> Quote:
        if snapshot.mid is None:
            return Quote.empty()
        self._mid_history.append(snapshot.mid)

        if len(self._mid_history) < self.vol_lookback:
            return Quote.empty()  # still warming up

        # σ² over the lookback window in log-return space
        recent = np.asarray(self._mid_history[-self.vol_lookback:])
        log_rets = np.diff(np.log(recent))
        sigma2 = float(np.var(log_rets, ddof=1))
        if sigma2 == 0.0:
            sigma2 = 1e-12  # avoid degenerate zero-variance regimes

        # Reservation price — skewed away from mid by inventory
        # Note: sigma2 here is per-step log-return variance. Multiplying by
        # mid² converts to a price-space variance term, which gives the
        # right units for the inventory adjustment.
        var_price = sigma2 * snapshot.mid ** 2
        r = snapshot.mid - self.inventory * self.gamma * var_price * self.T

        # Optimal full spread, also in price units
        spread = self.gamma * var_price * self.T + (2.0 / self.gamma) * np.log(
            1.0 + self.gamma / self.k
        )
        half = spread / 2.0

        return Quote(
            bid_price=r - half,
            bid_size=self.quote_size,
            ask_price=r + half,
            ask_size=self.quote_size,
        )

    def on_fill(self, side: str, price: float, size: float) -> None:
        if side == "buy":
            self.inventory += size
        elif side == "sell":
            self.inventory -= size
        else:
            raise ValueError(f"unknown fill side: {side!r}")

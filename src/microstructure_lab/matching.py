"""Simulated matching engine for L2 backtests.

Model: if the *next* snapshot's best ask crosses through our resting bid
price, an aggressive seller swept our level — we may have been filled.
Multiplied by a ``fill_probability`` parameter to account for queue
position (we're competing with other resting orders at the same level).

Limits, made explicit so the README can name them:

* **No queue-position model.** A real desk would estimate the fraction
  of resting volume that was filled, weighted by our arrival order in
  the queue. The MVP uses a single ``fill_probability`` instead.
* **No partial fills.** A fill is binary; either our full quote_size
  trades or none does. Real desks size-down their fills.
* **No latency.** Quotes are assumed to arrive at the venue
  instantaneously and rest until the next snapshot.

These are the bargained-for simplifications. Each can be relaxed later
(see Repo #5 README "What I'd build next").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .book import BookSnapshot
from .strategy import Quote


@dataclass
class Fill:
    """One executed trade against our resting quote."""

    timestamp: str
    side: str  # "buy" (we got hit on our bid) or "sell" (we got lifted on our ask)
    price: float
    size: float


def apply_fills(
    quote: Quote,
    next_snapshot: BookSnapshot,
    fill_probability: float = 0.3,
    rng: Optional[np.random.Generator] = None,
) -> List[Fill]:
    """Return any fills our ``quote`` produces against ``next_snapshot``.

    Conditions:

    * **Our bid is hit** if ``next_snapshot.best_ask <= quote.bid_price``.
      Means an aggressive seller pushed price down through our resting
      bid. We buy at ``quote.bid_price`` (our limit).
    * **Our ask is lifted** if ``next_snapshot.best_bid >= quote.ask_price``.
      Aggressive buyer pushed price up through our resting ask. We sell
      at ``quote.ask_price``.

    Each candidate fill is then accepted with probability
    ``fill_probability`` to stand in for queue position. Empty list if
    quote is inactive or no levels crossed.
    """
    if not quote.is_active or next_snapshot.mid is None:
        return []
    if not (0.0 <= fill_probability <= 1.0):
        raise ValueError("fill_probability must be in [0, 1]")
    if rng is None:
        rng = np.random.default_rng()

    fills: List[Fill] = []

    # Our bid: hit if best_ask crossed down through us
    if (
        quote.bid_price is not None
        and quote.bid_size > 0
        and next_snapshot.best_ask is not None
        and next_snapshot.best_ask <= quote.bid_price
    ):
        if rng.random() < fill_probability:
            fills.append(
                Fill(
                    timestamp=next_snapshot.timestamp,
                    side="buy",
                    price=quote.bid_price,
                    size=quote.bid_size,
                )
            )

    # Our ask: lifted if best_bid crossed up through us
    if (
        quote.ask_price is not None
        and quote.ask_size > 0
        and next_snapshot.best_bid is not None
        and next_snapshot.best_bid >= quote.ask_price
    ):
        if rng.random() < fill_probability:
            fills.append(
                Fill(
                    timestamp=next_snapshot.timestamp,
                    side="sell",
                    price=quote.ask_price,
                    size=quote.ask_size,
                )
            )

    return fills

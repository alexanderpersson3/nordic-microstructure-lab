"""Backtest loop — replays a BookSeries through a Strategy + matching engine.

For each consecutive pair (snap_t, snap_{t+1}):

1. Strategy emits a quote based on snap_t.
2. Matching engine reports any fills against snap_{t+1}'s book.
3. Each fill updates strategy inventory and our cash balance.
4. Equity is marked-to-market at snap_{t+1}'s mid:
       equity = cash + inventory * mid

Cash accounts for trade flow: a buy fill of size s at price p reduces
cash by s·p; a sell fill increases it by s·p. Inventory is in base
units (BTC), cash in quote units (USD).

No funding cost, no haircut on the inventory mark — both are simplifications
documented in the README. For an MVP they're acceptable; for a real desk's
PnL claim, both matter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from .book import BookSeries
from .matching import Fill, apply_fills
from .strategy import Quote, Strategy


@dataclass
class BacktestResult:
    """Everything the backtest loop emits."""

    equity: pd.Series              # mark-to-market over time
    cash: pd.Series                # cash balance over time
    inventory: pd.Series           # inventory in base units over time
    mid: pd.Series                 # underlying mid (for spread-captured calc)
    quote_bid: pd.Series           # strategy's bid quote per snapshot (NaN when empty)
    quote_ask: pd.Series           # strategy's ask quote per snapshot
    fills: List[Fill]              # the complete fill log
    initial_cash: float
    strategy_name: str

    @property
    def total_pnl(self) -> float:
        return float(self.equity.iloc[-1] - self.initial_cash)

    @property
    def n_fills(self) -> int:
        return len(self.fills)

    @property
    def n_buys(self) -> int:
        return sum(1 for f in self.fills if f.side == "buy")

    @property
    def n_sells(self) -> int:
        return sum(1 for f in self.fills if f.side == "sell")


def run_backtest(
    series: BookSeries,
    strategy: Strategy,
    strategy_name: str,
    initial_cash: float = 100_000.0,
    fill_probability: float = 0.3,
    seed: int = 0,
) -> BacktestResult:
    """Replay ``series`` through ``strategy`` and return the BacktestResult."""
    if len(series) < 2:
        raise ValueError("BookSeries must have at least 2 snapshots")

    rng = np.random.default_rng(seed)

    n = len(series)
    equity = np.full(n, np.nan)
    cash = np.full(n, np.nan)
    inventory = np.full(n, np.nan)
    mid = np.full(n, np.nan)
    quote_bid = np.full(n, np.nan)
    quote_ask = np.full(n, np.nan)
    fills: List[Fill] = []

    cur_cash = initial_cash

    # Initialise t=0 row from snap_0 alone (no quote-and-match yet)
    snap0 = series[0]
    equity[0] = cur_cash
    cash[0] = cur_cash
    inventory[0] = strategy.inventory
    mid[0] = snap0.mid if snap0.mid is not None else np.nan

    for i in range(n - 1):
        snap = series[i]
        next_snap = series[i + 1]

        q = strategy.quote(snap)
        if q.bid_price is not None:
            quote_bid[i] = q.bid_price
        if q.ask_price is not None:
            quote_ask[i] = q.ask_price

        new_fills = apply_fills(q, next_snap, fill_probability=fill_probability, rng=rng)
        for f in new_fills:
            fills.append(f)
            if f.side == "buy":
                cur_cash -= f.size * f.price
            else:
                cur_cash += f.size * f.price
            strategy.on_fill(f.side, f.price, f.size)

        cash[i + 1] = cur_cash
        inventory[i + 1] = strategy.inventory
        mid_next = next_snap.mid
        mid[i + 1] = mid_next if mid_next is not None else np.nan
        if mid_next is not None:
            equity[i + 1] = cur_cash + strategy.inventory * mid_next
        else:
            equity[i + 1] = cur_cash  # mid unknown: mark inventory at 0

    idx = pd.to_datetime([s.timestamp for s in series], utc=True)

    return BacktestResult(
        equity=pd.Series(equity, index=idx, name="equity"),
        cash=pd.Series(cash, index=idx, name="cash"),
        inventory=pd.Series(inventory, index=idx, name="inventory"),
        mid=pd.Series(mid, index=idx, name="mid"),
        quote_bid=pd.Series(quote_bid, index=idx, name="quote_bid"),
        quote_ask=pd.Series(quote_ask, index=idx, name="quote_ask"),
        fills=fills,
        initial_cash=initial_cash,
        strategy_name=strategy_name,
    )

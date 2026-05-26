"""Performance metrics for a market-making backtest.

Different from Repo #2's equity-strategy metrics — MM-specific quantities
matter more than pure Sharpe (which makes less sense at high frequency
with discrete fills).

Headline numbers:

* **Total P&L** in $ and in bps of volume traded.
* **Fill counts** (buys vs sells) — asymmetry is informative.
* **Inventory RMSE** — how close to flat did the strategy stay?
  Lower is better; this is the dimension Avellaneda-Stoikov optimises.
* **Max inventory** — worst directional exposure during the run.
* **Captured spread (bps)** — average gross PnL per shares-traded,
  expressed in bps of mid price. Net of any directional move on
  inventory.
* **Sharpe** — kept for comparability with the rest of the portfolio,
  but with a heavier-than-usual caveat at HF.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .backtest import BacktestResult

SECONDS_PER_YEAR = 252 * 24 * 3600


@dataclass
class MMStats:
    """Headline numbers for one strategy run."""

    strategy_name: str
    total_pnl: float
    total_pnl_bps_of_volume: float
    n_fills: int
    n_buys: int
    n_sells: int
    buy_sell_asymmetry: float       # |n_buys - n_sells| / n_fills
    fill_rate_per_snapshot: float   # fills / opportunities
    max_inventory_abs: float
    inventory_rmse: float           # RMS of |inventory| over snapshots
    captured_spread_bps: float
    sharpe_ratio_annualized: float
    duration_seconds: float

    def as_dict(self) -> dict:
        return {
            "strategy": self.strategy_name,
            "total_pnl": round(self.total_pnl, 4),
            "total_pnl_bps_of_volume": round(self.total_pnl_bps_of_volume, 3),
            "n_fills": self.n_fills,
            "n_buys": self.n_buys,
            "n_sells": self.n_sells,
            "buy_sell_asymmetry": round(self.buy_sell_asymmetry, 3),
            "fill_rate_per_snapshot": round(self.fill_rate_per_snapshot, 4),
            "max_inventory_abs": round(self.max_inventory_abs, 6),
            "inventory_rmse": round(self.inventory_rmse, 6),
            "captured_spread_bps": round(self.captured_spread_bps, 3),
            "sharpe_ratio_annualized": round(self.sharpe_ratio_annualized, 3),
            "duration_seconds": round(self.duration_seconds, 1),
        }


def compute_mm_stats(result: BacktestResult) -> MMStats:
    """Compute headline MM stats for a :class:`BacktestResult`."""
    if result.equity.empty:
        raise ValueError("Empty equity series — nothing to summarize")

    n_fills = result.n_fills
    n_buys = result.n_buys
    n_sells = result.n_sells
    asymmetry = abs(n_buys - n_sells) / n_fills if n_fills > 0 else 0.0

    total_pnl = result.total_pnl

    # Volume traded in USD notional
    volume_usd = sum(f.size * f.price for f in result.fills)
    pnl_bps_of_vol = (total_pnl / volume_usd * 1e4) if volume_usd > 0 else 0.0

    # Fill rate per snapshot opportunity (excluding the last snapshot which
    # has no "next" to match against, and warmup periods where quote was empty)
    n_opportunities = (~result.quote_bid.isna()).sum() + (~result.quote_ask.isna()).sum()
    # An "opportunity" = one side of one quote at one snapshot
    fill_rate = (n_fills / n_opportunities) if n_opportunities > 0 else 0.0

    inv_array = result.inventory.dropna().to_numpy()
    max_inv_abs = float(np.max(np.abs(inv_array))) if len(inv_array) > 0 else 0.0
    inv_rmse = float(np.sqrt(np.mean(inv_array ** 2))) if len(inv_array) > 0 else 0.0

    # Captured spread: average per-fill PnL contribution in bps of mid.
    # The right way to do this is round-trip-based (each buy paired with a
    # subsequent sell), but for MVP we just use total_pnl / volume.
    captured_spread_bps = pnl_bps_of_vol

    # Sharpe: annualised, on per-snapshot equity log-returns.
    eq_array = result.equity.dropna().to_numpy()
    if len(eq_array) < 2 or eq_array[0] <= 0:
        sharpe = 0.0
        duration_seconds = 0.0
    else:
        log_returns = np.diff(np.log(np.maximum(eq_array, 1e-9)))
        per_step_std = float(np.std(log_returns, ddof=1))
        per_step_mean = float(np.mean(log_returns))
        idx = result.equity.dropna().index
        duration_seconds = float((idx[-1] - idx[0]).total_seconds())
        steps = max(len(log_returns), 1)
        seconds_per_step = duration_seconds / steps if steps > 0 else 1.0
        steps_per_year = SECONDS_PER_YEAR / seconds_per_step if seconds_per_step > 0 else 0.0
        if per_step_std > 0 and steps_per_year > 0:
            sharpe = (per_step_mean / per_step_std) * np.sqrt(steps_per_year)
        else:
            sharpe = 0.0

    return MMStats(
        strategy_name=result.strategy_name,
        total_pnl=total_pnl,
        total_pnl_bps_of_volume=pnl_bps_of_vol,
        n_fills=n_fills,
        n_buys=n_buys,
        n_sells=n_sells,
        buy_sell_asymmetry=asymmetry,
        fill_rate_per_snapshot=fill_rate,
        max_inventory_abs=max_inv_abs,
        inventory_rmse=inv_rmse,
        captured_spread_bps=captured_spread_bps,
        sharpe_ratio_annualized=sharpe,
        duration_seconds=duration_seconds,
    )


def format_stats_table(stats: MMStats) -> str:
    """Pretty-print stats for the CLI."""
    d = stats.as_dict()
    width = max(len(k) for k in d) + 2
    lines = [f"# {stats.strategy_name}"]
    for k, v in d.items():
        if k == "strategy":
            continue
        lines.append(f"  {k:<{width}}  {v}")
    return "\n".join(lines)

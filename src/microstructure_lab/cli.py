"""Command-line entry point for nordic-microstructure-lab.

Usage::

    microlab simulate                    # AS vs constant-spread, defaults
    microlab simulate --plot             # also write equity+inventory PNG
    microlab simulate --out-dir foo/     # custom output directory

Single subcommand for the MVP. Side-by-side comparison of A-S vs
constant-spread on the same synthetic stream is the demo.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import click
import numpy as np

from . import __version__
from .backtest import run_backtest
from .metrics import compute_mm_stats, format_stats_table
from .strategy import AvellanedaStoikovStrategy, ConstantSpreadStrategy
from .synthetic import generate_synthetic_book


@click.group()
@click.version_option(__version__, prog_name="microlab")
def main():
    """nordic-microstructure-lab — simulator-backed MM lab."""


@main.command()
@click.option("--n-snapshots", default=2000, show_default=True)
@click.option("--interval-seconds", default=1.0, show_default=True)
@click.option("--start-mid", default=50_000.0, show_default=True)
@click.option("--annualized-vol", default=1.5, show_default=True,
              help="GBM σ for the synthetic mid; BTC-like vol")
@click.option("--mean-half-spread-bps", default=6.0, show_default=True,
              help="Synthetic book mean half-spread")
@click.option("--cs-half-spread-bps", default=3.0, show_default=True,
              help="Constant-spread strategy quoting half-spread; tighter than book = inside BBO")
@click.option("--as-gamma", default=0.001, show_default=True)
@click.option("--as-k", default=1.5, show_default=True)
@click.option("--as-T", default=1.0, show_default=True)
@click.option("--vol-lookback", default=60, show_default=True)
@click.option("--quote-size", default=0.01, show_default=True,
              help="Strategy quote size in base units (BTC)")
@click.option("--fill-probability", default=0.6, show_default=True)
@click.option("--initial-cash", default=100_000.0, show_default=True)
@click.option("--seed", default=42, show_default=True)
@click.option("--out-dir", default="data/sample", show_default=True,
              type=click.Path(file_okay=False))
@click.option("--plot/--no-plot", default=True, show_default=True)
def simulate(
    n_snapshots, interval_seconds, start_mid, annualized_vol,
    mean_half_spread_bps, cs_half_spread_bps,
    as_gamma, as_k, as_t, vol_lookback, quote_size,
    fill_probability, initial_cash, seed, out_dir, plot,
):
    """Run AS vs constant-spread side-by-side on a synthetic L2 stream."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # 1. Generate synthetic L2 — same series for both strategies for apples-to-apples
    series = generate_synthetic_book(
        product="BTC-USD",
        n_snapshots=n_snapshots,
        interval_seconds=interval_seconds,
        start_mid=start_mid,
        annualized_vol=annualized_vol,
        mean_half_spread_bps=mean_half_spread_bps,
        rng=np.random.default_rng(seed),
    )
    click.echo(f"Generated {len(series)} synthetic snapshots @ {interval_seconds}s "
               f"(start mid={start_mid}, ann.vol={annualized_vol})", err=True)

    # 2. Run both strategies
    cs_strat = ConstantSpreadStrategy(half_spread_bps=cs_half_spread_bps, quote_size=quote_size)
    as_strat = AvellanedaStoikovStrategy(
        gamma=as_gamma, k=as_k, T=as_t, vol_lookback=vol_lookback, quote_size=quote_size,
    )

    cs_result = run_backtest(
        series, cs_strat, strategy_name="ConstantSpread",
        initial_cash=initial_cash, fill_probability=fill_probability, seed=seed,
    )
    as_result = run_backtest(
        series, as_strat, strategy_name="AvellanedaStoikov",
        initial_cash=initial_cash, fill_probability=fill_probability, seed=seed,
    )

    cs_stats = compute_mm_stats(cs_result)
    as_stats = compute_mm_stats(as_result)

    click.echo()
    click.echo(format_stats_table(cs_stats))
    click.echo()
    click.echo(format_stats_table(as_stats))
    click.echo()
    click.echo(_compare_one_line(cs_stats, as_stats))

    # 3. Write CSV artifacts (each strategy's equity + inventory + cash + quotes)
    for r in (cs_result, as_result):
        csv_path = out / f"{r.strategy_name.lower()}_run.csv"
        df = (
            r.equity.to_frame("equity")
            .join(r.cash.to_frame("cash"))
            .join(r.inventory.to_frame("inventory"))
            .join(r.mid.to_frame("mid"))
            .join(r.quote_bid.to_frame("quote_bid"))
            .join(r.quote_ask.to_frame("quote_ask"))
        )
        df.to_csv(csv_path)
        click.echo(f"wrote {csv_path}", err=True)

    if plot:
        png_path = out / "comparison.png"
        _plot_comparison(cs_result, as_result, png_path)
        click.echo(f"wrote {png_path}", err=True)


def _compare_one_line(cs, as_) -> str:
    inv_ratio = as_.inventory_rmse / cs.inventory_rmse if cs.inventory_rmse > 0 else float("nan")
    pnl_diff = as_.total_pnl - cs.total_pnl
    return (
        f"Comparison: A-S vs ConstantSpread — "
        f"inventory_rmse {as_.inventory_rmse:.4f} vs {cs.inventory_rmse:.4f} "
        f"(ratio {inv_ratio:.2f}x), "
        f"PnL {as_.total_pnl:.2f} vs {cs.total_pnl:.2f} (Δ {pnl_diff:+.2f})"
    )


def _plot_comparison(cs_result, as_result, output_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    # Top: equity comparison
    ax = axes[0]
    ax.plot(cs_result.equity.index, cs_result.equity.values, color="#999",
            label=f"{cs_result.strategy_name}", linewidth=1.2)
    ax.plot(as_result.equity.index, as_result.equity.values, color="#1f77b4",
            label=f"{as_result.strategy_name}", linewidth=1.5)
    ax.set_ylabel("Equity ($)")
    ax.set_title("Equity curve — ConstantSpread vs Avellaneda-Stoikov on synthetic L2")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)

    # Middle: inventory comparison
    ax = axes[1]
    ax.plot(cs_result.inventory.index, cs_result.inventory.values, color="#999",
            label=cs_result.strategy_name, linewidth=1.0)
    ax.plot(as_result.inventory.index, as_result.inventory.values, color="#1f77b4",
            label=as_result.strategy_name, linewidth=1.2)
    ax.axhline(y=0, color="#aaa", linewidth=0.5, linestyle="--")
    ax.set_ylabel("Inventory (BTC)")
    ax.set_title("Inventory — A-S should stay closer to zero")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)

    # Bottom: mid price (the underlying)
    ax = axes[2]
    ax.plot(as_result.mid.index, as_result.mid.values, color="#666", linewidth=0.8)
    ax.set_ylabel("Mid ($)")
    ax.set_title("Synthetic mid (BTC-USD GBM)")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("Time")

    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()

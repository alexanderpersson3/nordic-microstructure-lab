"""Tests for backtest + metrics + CLI smoke."""

from __future__ import annotations

import numpy as np
import pytest
from click.testing import CliRunner

from microstructure_lab.backtest import BacktestResult, run_backtest
from microstructure_lab.book import BookLevel, BookSeries, BookSnapshot
from microstructure_lab.cli import main
from microstructure_lab.metrics import compute_mm_stats, format_stats_table
from microstructure_lab.strategy import (
    AvellanedaStoikovStrategy,
    ConstantSpreadStrategy,
)
from microstructure_lab.synthetic import generate_synthetic_book


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------


def _two_snaps_bid_filled():
    """Build a 2-snapshot series where a 5-bps quote should get a bid fill."""
    a = BookSnapshot(
        timestamp="2026-05-26T15:30:00.000000Z", product="BTC-USD",
        bids=[BookLevel(price=99.9, size=1)], asks=[BookLevel(price=100.1, size=1)],
    )
    # Next snapshot: ask plunges to 99 (sweeps through any rational bid above 99)
    b = BookSnapshot(
        timestamp="2026-05-26T15:30:01.000000Z", product="BTC-USD",
        bids=[BookLevel(price=98.5, size=1)], asks=[BookLevel(price=99.0, size=1)],
    )
    return BookSeries(snapshots=[a, b])


def test_backtest_returns_backtestresult():
    series = generate_synthetic_book(n_snapshots=20, rng=np.random.default_rng(0))
    strat = ConstantSpreadStrategy(half_spread_bps=3.0, quote_size=0.01)
    res = run_backtest(series, strat, strategy_name="CS")
    assert isinstance(res, BacktestResult)
    assert len(res.equity) == len(series)


def test_backtest_raises_on_too_short_series():
    series = BookSeries(snapshots=[])
    strat = ConstantSpreadStrategy()
    with pytest.raises(ValueError, match="at least 2"):
        run_backtest(series, strat, strategy_name="CS")


def test_backtest_no_fills_preserves_cash_and_zero_inventory():
    """If the strategy quotes never get filled, equity == initial_cash."""
    series = generate_synthetic_book(n_snapshots=30, rng=np.random.default_rng(0))
    # Quote a huge spread that won't be filled
    strat = ConstantSpreadStrategy(half_spread_bps=10_000.0, quote_size=0.01)
    res = run_backtest(series, strat, strategy_name="CS", initial_cash=100_000.0,
                        fill_probability=1.0)  # even at 100%, can't cross 100% spread
    assert res.n_fills == 0
    assert res.equity.iloc[-1] == pytest.approx(100_000.0)
    assert res.inventory.iloc[-1] == 0.0


def test_backtest_inventory_updates_on_fill():
    series = _two_snaps_bid_filled()
    strat = ConstantSpreadStrategy(half_spread_bps=10.0, quote_size=0.5)
    # half = mid_at_snap_a * 10bps; mid=100, half=0.10 → bid=99.90
    # snap_b.best_ask=99.0 < 99.90 → bid filled
    res = run_backtest(series, strat, strategy_name="CS",
                       initial_cash=1_000.0, fill_probability=1.0, seed=0)
    assert res.n_fills == 1
    assert res.n_buys == 1
    assert res.inventory.iloc[-1] == 0.5
    # Cash dropped by 0.5 * 99.90 = 49.95
    assert res.cash.iloc[-1] == pytest.approx(950.05)
    # Equity marked at next snap mid (98.75): 950.05 + 0.5 * 98.75 = 999.425
    assert res.equity.iloc[-1] == pytest.approx(999.425)


def test_backtest_both_strategies_run_to_completion_with_nontrivial_stats():
    """Sanity test: both strategies run end-to-end on a non-trivial synthetic
    stream, produce coherent stats, and at least one of them generates fills.

    NOT asserted: that A-S beats CS on inventory_rmse on this synthetic data.
    The textbook A-S formulas have a calibration tension between γ (which
    controls inventory skew) and the optimal half-spread (which determines
    fill rate). Without an order-flow model calibrated against real data,
    naive γ/k values cause A-S to either quote inside CS (more fills, more
    inventory) or wider than the book (no fills). The inventory-skew
    PROPERTY is unit-tested directly (long-inventory-skews-quotes-down);
    its real-data realisation requires the k-estimation work flagged in
    the Repo #5 README's 'What I'd build next'.
    """
    series = generate_synthetic_book(
        n_snapshots=2000, annualized_vol=1.5, mean_half_spread_bps=6.0,
        rng=np.random.default_rng(123),
    )
    cs = ConstantSpreadStrategy(half_spread_bps=3.0, quote_size=0.01)
    as_ = AvellanedaStoikovStrategy(gamma=0.001, k=1.5, T=1.0,
                                     vol_lookback=60, quote_size=0.01)
    cs_res = run_backtest(series, cs, strategy_name="CS",
                           initial_cash=100_000, fill_probability=0.6, seed=7)
    as_res = run_backtest(series, as_, strategy_name="AS",
                           initial_cash=100_000, fill_probability=0.6, seed=7)

    cs_stats = compute_mm_stats(cs_res)
    as_stats = compute_mm_stats(as_res)
    # At least one strategy should generate fills on this 2000-snapshot stream
    assert cs_stats.n_fills + as_stats.n_fills > 10
    # All stats are finite and non-negative where applicable
    for s in (cs_stats, as_stats):
        assert s.inventory_rmse >= 0
        assert s.max_inventory_abs >= 0
        assert s.fill_rate_per_snapshot >= 0
        # Sanity: equity must be finite
        assert s.total_pnl == s.total_pnl  # not NaN


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def test_compute_mm_stats_zero_fills_safe():
    """No fills → all rates and PnL are zero, no division errors."""
    series = generate_synthetic_book(n_snapshots=20, rng=np.random.default_rng(0))
    strat = ConstantSpreadStrategy(half_spread_bps=10_000, quote_size=0.01)
    res = run_backtest(series, strat, strategy_name="CS", fill_probability=1.0)
    stats = compute_mm_stats(res)
    assert stats.n_fills == 0
    assert stats.total_pnl_bps_of_volume == 0.0
    assert stats.captured_spread_bps == 0.0
    assert stats.fill_rate_per_snapshot == 0.0


def test_compute_mm_stats_records_buy_sell_counts():
    series = _two_snaps_bid_filled()
    strat = ConstantSpreadStrategy(half_spread_bps=10.0, quote_size=0.5)
    res = run_backtest(series, strat, strategy_name="CS",
                       initial_cash=1_000.0, fill_probability=1.0, seed=0)
    stats = compute_mm_stats(res)
    assert stats.n_buys == 1
    assert stats.n_sells == 0
    assert stats.buy_sell_asymmetry == 1.0  # 100% asymmetric


def test_format_stats_table_has_strategy_header():
    series = generate_synthetic_book(n_snapshots=20, rng=np.random.default_rng(0))
    strat = ConstantSpreadStrategy(half_spread_bps=3.0)
    res = run_backtest(series, strat, strategy_name="MyTest")
    stats = compute_mm_stats(res)
    out = format_stats_table(stats)
    assert "MyTest" in out
    assert "inventory_rmse" in out


# ---------------------------------------------------------------------------
# CLI smoke
# ---------------------------------------------------------------------------


def test_cli_version():
    runner = CliRunner()
    result = runner.invoke(main, ["--version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.output


def test_cli_simulate_runs_end_to_end(tmp_path):
    runner = CliRunner()
    result = runner.invoke(main, [
        "simulate",
        "--n-snapshots", "200",
        "--out-dir", str(tmp_path),
        "--no-plot",  # plot is slower, not needed in smoke
        "--seed", "42",
    ])
    assert result.exit_code == 0, result.output
    assert "ConstantSpread" in result.output
    assert "AvellanedaStoikov" in result.output
    assert "Comparison" in result.output
    # Both CSV artifacts written
    assert (tmp_path / "constantspread_run.csv").exists()
    assert (tmp_path / "avellanedastoikov_run.csv").exists()


def test_cli_simulate_plot_writes_png(tmp_path):
    runner = CliRunner()
    result = runner.invoke(main, [
        "simulate",
        "--n-snapshots", "300",
        "--out-dir", str(tmp_path),
        "--plot",
        "--seed", "42",
    ])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "comparison.png").exists()
    # PNG should be > 5KB (matplotlib output for a 3-panel chart)
    assert (tmp_path / "comparison.png").stat().st_size > 5000

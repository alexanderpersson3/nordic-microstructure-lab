"""nordic-microstructure-lab — simulator-backed MM and execution.

Public API:

    book           — LimitOrderBook + BookSnapshot data structures
    synthetic      — deterministic synthetic L2 generator (tests + demos)
    coinbase       — live Coinbase L2 snapshot fetcher (real-data path)
    strategy       — quoting / execution strategies (Avellaneda-Stoikov + benchmarks)  [next turn]
    matching       — simulated fill matching against incoming book updates       [next turn]
    backtest       — replay loop                                                  [next turn]
    metrics        — spread captured, inventory variance, P&L, fill rate          [next turn]
    cli            — microlab entry point                                         [next turn]

See README.md for scope and research basis.
"""

__version__ = "0.1.0"

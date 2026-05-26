# Nordic Microstructure Lab

> A simulator-based execution & quoting lab — latency, queue position, fill
> probability, implementation shortfall, inventory risk. The heaviest repo, and
> deliberately the one you ship **last**, once trust is already won.

![License](https://img.shields.io/badge/code-MIT-green)
![Status](https://img.shields.io/badge/status-planned-lightgrey)

## Why this matters

Market-making and execution desks live and die on microstructure: where your
order sits in the queue, how latency moves your fill probability, what inventory
risk you're carrying. A notebook that classifies the next tick is not interesting
to them. A simulator-backed study of spread, fills, and inventory under explicit
latency assumptions is exactly their language.

## Research basis

- **Avellaneda & Stoikov (2008), *Quantitative Finance*** — inventory-aware
  optimal market making; the reservation-price / spread framework.
- **Cont, Stoikov & Talreja (2010), *Operations Research*** — a stochastic model
  of limit-order-book dynamics.
- **Byrd, Hybinette & Balch (2020), ABIDES** — high-fidelity, agent-based market
  simulator with pairwise latency and NASDAQ ITCH/OUCH-style protocols
  (BSD-3-Clause; the JPMC fork is actively maintained).
- **Zhang, Zohren & Roberts (2019), DeepLOB, *IEEE TSP*** — LOB data carries
  signal, but classification accuracy ≠ tradable edge.
- **Master's thesis to reverse-engineer (surfaced — read & vet next):**
  - KTH, *Generative models of limit order books* —
    [kth.diva-portal.org](https://kth.diva-portal.org/smash/get/diva2:1556150/FULLTEXT01.pdf)
  - Companion paper on our exact toolchain: *Optimal Execution with Reinforcement
    Learning* (built on ABIDES) — [arxiv.org](https://arxiv.org/abs/2411.06389)

  *Math we're stealing:* LOB state representation and an RL execution policy,
  benchmarked inside ABIDES against TWAP/VWAP.

- **Frontier to push beyond (2025–2026):** *Deep RL for Optimal Trading with
  Partial Information* ([arXiv 2511.00190](https://arxiv.org/abs/2511.00190)); *Deep
  RL in Non-Markov Market-Making* (MDPI Risks, 2025). Target: an RL quoting /
  execution policy benchmarked in ABIDES against TWAP/VWAP.

**Hypothesis:** execution edge is structural and measurable in simulation before
it's risked in production; the same strategy code must run in backtest, sim, and
live without a single logic change.

## Data

| Source | Provides | Cost | License caveat |
|---|---|---|---|
| ABIDES simulator | Synthetic high-fidelity LOB | Free | BSD-3 |
| Coinbase / Binance L2 feeds | Real order-book *proxy* | Free | Public WS |
| Nasdaq Nordic feeds | Real Nordic equity microstructure | Paid | **Licensed — roadmap only** |

## System design

```mermaid
flowchart LR
    A[ABIDES sim / crypto L2] --> B[Order-book state]
    B --> C[Quoting / execution strategy]
    C --> D[Matching w/ queue + latency]
    D --> E[Fills, shortfall, inventory P&L]
    E --> F[Benchmark vs TWAP/VWAP]
```

## Results

*(MVP target)* A quoting or execution policy benchmarked against TWAP/VWAP or a
simple market-making rule, with a latency histogram and fill-probability /
inventory-risk curves.

## Risks & limitations

Sim ≠ reality · crypto proxy ≠ Nordic equities · latency assumptions · adverse
selection not fully modelled · no licensed venue data in the MVP. The roadmap is
explicit that firm-grade proof needs a licensed Nordic feed.

## What I'd build next for a real firm

1. Plug in a licensed Nasdaq Nordic feed and re-run the study on real depth.
2. Kernel-bypass / SBE decoding path for a true low-latency engine.
3. Shared strategy interface with the backtester and a live FIX gateway.

## Reproducibility

```bash
pip install -r requirements.txt
# ABIDES installed from source — see requirements.txt note
python -m microstructure_lab.run_sim --strategy avellaneda_stoikov
pytest
```

---

*Built to the standards in [`PORTFOLIO_POLICY.md`](../PORTFOLIO_POLICY.md).*

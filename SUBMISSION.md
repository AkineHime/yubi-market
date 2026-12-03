**Submission Header:** Problem 3 – Adversarial Market-Making Agent
**Candidate Name:** Mohamed Nadeem
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BCE2091
**GitHub Repository Link:** https://github.com/AkineHime/yubi-market
**Target Commit Hash:** `TBD-at-freeze`

## 1. Problem Definition
A market maker quotes a bid and an ask and earns the spread. It loses through **inventory risk** (holding while price moves) and **adverse selection** (informed or faster traders hit only stale quotes). Goal: quote profitably, never breach risk limits, and survive toxic flow, jumps, crashes, spoofing and rival agents.

## 2. Solution Approach
1. The agent receives a `MarketView`: the book, the public tape, and its own fills, position and orders. It never sees the hidden true value.
2. It ignores its own orders, updates its estimators, and computes fair value and toxicity.
3. It quotes with Avellaneda–Stoikov, widened by toxicity, flow imbalance and jumps.
4. A strategy-independent **risk gate** filters every action.
5. `mm serve` (stdin) or `mm ws` (WebSocket) connects external harnesses: snapshots or deltas.

**Trade-offs:** discrete steps, not events (deterministic; snipers still punish stale quotes). Closed-form model, not reinforcement learning (explainable, less overfitting).

## 3. User Interface
`mm demo`: live dashboard; trigger crashes or informed traders and watch quotes, position and a plain-English log react. `mm run` writes an HTML report: decision diagram, flash-crash walkthrough, per-market behaviour, safety checks.

## 4. System Architecture & Technical Approach
- **Reservation price:** r = s − q·γ·σ²·τ (q = inventory).
- **Half-spread:** δ = ½[γσ²τ + (2/γ)·ln(1+γ/k)]·(1+κ·toxicity), with a rolling τ (no end of day).
- **Learned fill rate:** k is fitted online from λ(δ) = A·e^(−kδ), using how far aggressive trades reach (decayed, bounded).
- **One-sided book:** fair stays consistent with the visible side; spreads widen.
- **Fair value:** the microprice, with touch sizes capped so spoofed size can't drag it.
- **Toxicity:** excess **VPIN** plus an EWMA of our own fills' **markouts**. A 4σ move triggers a jump cooldown.
- **Order book:** a deque per level, a bisect price index, oid and owner indexes (O(1) cancels). Estimators are O(1).
- **Accounting:** exact integers, so conservation is asserted exactly.

## 5. Invariants, Concurrency & Edge Conditions
Checked every step:
- **Worst-case inventory:** `q_max + open_buys ≤ L` and `q_min − open_sells ≥ −L` so |q| ≤ L even if everything fills, counting unconfirmed orders and cancels on async venues.
- **No double fills:** no fill after a cancel, and positions and cash plus fees each sum to zero.
- **Book integrity:** never crossed, price-time priority intact, no self-trades.
- **Quote hygiene:** quotes are post-only, inside a price band, and never cross our own quotes.
- **Kill switch:** trips on absolute loss *or* drawdown from peak, then the agent only cancels and reduces.
- **Bad data:** malformed views (NaN, crossed, infinite) result in a cancel only.
- **Determinism:** the same seed gives the same fill log, byte for byte.

**Tests:** 156, including Hypothesis property tests and adversarial cases: snipers, flash crash, spoofing, one-sided sweeps, garbage feeds, learning manipulation, self-play.

## 6. Empirical Benchmarks
Solo runs in identical seeded worlds: 20 held-out seeds × 3,000 steps, plus 60 unseen random worlds. P&L in ticks·lots at true value.

| World | Ours: P&L / Sharpe / MaxDD | Plain A-S | Fixed spread |
|---|---|---|---|
| Unseen random | **18,127 / 11.1 / 1,206** | 4,010 / 4.0 / 2,093 | −5,276 / 0.0 / 10,947 |
| Empty market | **36,940 / 17.8** / 625 | 8,364 / 11.3 / 486 | 8,135 / 7.2 / 599 |
| Flash crash | 10,689 / **7.5 / 2,341** | 11,376 / 6.2 / 2,342 | 12,252 / 2.2 / 4,850 |

- **Tournament** (shared book, 90 rounds): best mean Sharpe (4.7) and most wins (39).
- **Decision latency:** p50 51 µs, p99 80 µs.
- **Correctness:** 34,000 audited steps, 0 violations.
- **Environment:** Python 3.12, numpy 2.5.5, 16 cores; tuning used training seeds only.

**Honest gap:** calm, trending and toxic markets trail plain A-S by 3–10% of P&L; copies of our agent herd in thin books (DEFENSE §2.8).

## 7. Trade-Off Analysis & Scalability Limits
- **Python over C++:** correctness first, at the cost of microseconds.
- **Clipping, not rejecting, orders:** keeps quoting near limits.
- **Learning only the fill curve:** bounded and seed-deterministic. GLFT was tried: no gain over A-S.

**At 10× load**, agent decisions take ~55% of each step (mostly the risk gate), snapshots ~17%. Remedy: a Rust core via PyO3, incremental book diffs, one process per instrument.

## 8. AI Assistance Audit Log
**Tool:** Claude Code (Claude Opus 5.5). Full log: `docs/ai-audit.md`.
1. **Risk gate:** it assumed take orders fully fill, overstating sell headroom. Fixed with `q_hi`/`q_lo` bounds; mutation-tested.
2. **Kill switch:** loss measured from zero never fired once in profit. Fix: a drawdown trigger.
3. **Flattening:** the kill-switch branch dropped the worst-case check. Hypothesis found it; now pinned as a regression.

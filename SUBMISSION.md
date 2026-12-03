**Submission Header:** Problem 3 – Adversarial Market-Making Agent
**Candidate Name:** Mohamed Nadeem
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BCE2091
**GitHub Repository Link:** https://github.com/AkineHime/yubi-market
**Target Commit Hash:** `TBD-at-freeze`

## 1. Problem Definition
A market maker quotes a bid and an ask and earns the spread. It loses through **inventory risk** (holding a position while the price moves) and **adverse selection** (informed or faster traders hit only quotes that are already wrong). Goal: quote profitably, never breach risk limits, and survive toxic flow, jumps, crashes, spoofing and rival agents.

## 2. Solution Approach
1. The agent receives a `MarketView`: the book, the public tape, and its own fills, position and orders. It never sees the hidden true value.
2. It ignores its own orders, updates its estimators, and computes fair value and toxicity.
3. It quotes with Avellaneda–Stoikov, widened by toxicity, flow imbalance and jumps.
4. A strategy-independent **risk gate** filters every action.
5. `mm serve` (stdin) or `mm ws` (WebSocket) connects external harnesses: snapshots or deltas.

**Trade-offs:** discrete steps rather than events (deterministic, and snipers still punish stale quotes). A closed-form model rather than reinforcement learning (explainable, less overfitting).

## 3. User Interface
`mm demo`: live browser dashboard; trigger crashes or informed traders, and quotes, position and a plain-English log react. `mm run` writes an HTML report: decision diagram, flash-crash walkthrough, per-market behaviour, safety checks.

## 4. System Architecture & Technical Approach
- **Reservation price:** r = s − q·γ·σ²·τ (q = inventory).
- **Half-spread:** δ = ½[γσ²τ + (2/γ)·ln(1+γ/k)]·(1+κ·toxicity), with a rolling τ because a continuous market has no end of day.
- **Fair value:** the microprice, with touch sizes capped so spoofed size can't drag it.
- **Toxicity:** excess **VPIN** plus an EWMA of our own fills' **markouts**. A 4σ move triggers a jump cooldown.
- **Order book:** a deque per level, a bisect price index, oid and owner indexes (O(1) cancels).
- **Estimators:** O(1) per update.
- **Accounting:** exact integers, so conservation is asserted exactly.

## 5. Invariants, Concurrency & Edge Conditions
Checked every step:
- **Worst-case inventory:** `q_max + open_buys ≤ L` and `q_min − open_sells ≥ −L` under every take-order outcome, so |q| ≤ L even if everything fills, including unconfirmed orders and cancels on an async venue.
- **No double fills:** no fill after a cancel, and positions and cash plus fees each sum to zero.
- **Book integrity:** never crossed, price-time priority intact, no self-trades.
- **Quote hygiene:** quotes are post-only, inside a price band, and never cross our own quotes.
- **Kill switch:** trips on absolute loss *or* drawdown from peak, then the agent only cancels and reduces.
- **Bad data:** malformed views (NaN, crossed, infinite) result in a cancel only.
- **Determinism:** the same seed gives the same fill log, byte for byte.

**Tests:** 146, including Hypothesis property tests (random order flow, hostile action lists, audited random worlds) and adversarial cases: snipers, a flash crash, spoofing, a one-sided sweeper and garbage feeds.

## 6. Empirical Benchmarks
Agents ran solo in identical seeded worlds, over 20 held-out seeds × 3,000 steps plus 30 unseen random worlds. P&L is in ticks·lots, marked to true value.

| World | Ours: P&L / Sharpe / MaxDD | Plain A-S | Fixed spread |
|---|---|---|---|
| Unseen random | **7,114 / 8.1 / 1,368** | 4,866 / 5.5 / 1,652 | −3,179 / 0.8 / 9,683 |
| Flash crash | 11,029 / **7.5 / 2,291** | 11,376 / 6.2 / 2,342 | 12,252 / 2.2 / 4,850 |
| Spoofing | 12,768 / **34.2** / 47 | 9,850 / 25.7 / 59 | 17,838 / 21.0 / 222 |

- **Tournament** (shared book, 90 rounds): best mean Sharpe (2.5) and most wins (33).
- **Decision latency:** p50 44 µs, p99 73 µs.
- **Correctness:** 34,000 audited step checks, 0 violations.
- **Environment:** Python 3.12, numpy 2.5.5, 16 cores. Calibration used training seeds 0–2.

**Honest gap:** in benign markets (calm: 12,790 vs 12,975), toxicity defence costs 1–3% of P&L against plain A-S, an insurance premium.

## 7. Trade-Off Analysis & Scalability Limits
- **Python over C++:** three days went to correctness, at the cost of microseconds.
- **Clipping over rejecting orders:** keeps quoting near limits.
- **Fixed parameters over online learning:** reproducible.

**At 10× load**, profiling shows agent decision code takes about 55% of each step (largely the risk gate) and snapshots about 17%. Remedy: a Rust core via PyO3, incremental book diffs, one process per instrument.

## 8. AI Assistance Audit Log
**Tool:** Claude Code (Claude Opus 5.5). Full log: `docs/ai-audit.md`.
1. **Risk gate:** it assumed take orders fully fill, overstating sell headroom. Fixed with `q_hi`/`q_lo` bounds; mutation-tested.
2. **Kill switch:** loss measured from zero never fired once in profit. Fix: a drawdown trigger.
3. **Flattening:** the kill-switch branch dropped the worst-case check. Hypothesis found it; now pinned as a regression.

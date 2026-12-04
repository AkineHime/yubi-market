# Adversarial Market-Making Agent (Yubi Problem 3)

![ci](https://github.com/AkineHime/yubi-market/actions/workflows/ci.yml/badge.svg)

An automated market maker that quotes two-sided markets profitably while defending itself against adverse selection, toxic flow, jumps, crashes and spoofing. It comes with a deterministic exchange simulator to prove it, a property-based invariant test suite, and a JSON-lines bridge so any external tournament harness can drive it.

## What the agent does

- **Quotes around a fair value it can defend.** Fair value is the microprice of the outside book, with touch sizes capped so a spoofed order cannot drag it.
- **Skews against its inventory.** Avellaneda–Stoikov reservation price: holding a long position lowers both quotes so it sells more easily, and the reverse when short.
- **Learns how far trades reach.** It fits the fill curve λ(δ) = A·e^(−kδ) online from the public tape, so the spread matches the market it is actually in. The fit is bounded and a minimum spread always applies, so rivals cannot talk it into quoting too tight.
- **Widens when the flow turns toxic.** Excess VPIN and the markouts of its own fills raise a toxicity score in [0, 1] that widens the spread. A 4σ move triggers a jump cooldown.
- **Keeps quoting in a one-sided book, but wider.** With only bids or only asks visible, fair value is held consistent with the visible side.
- **Can never breach its limits.** A risk gate, separate from the strategy, clips every order so the position stays within limits even if every open order fills. A kill switch on loss or drawdown cancels everything and only reduces the position.

## One command

```bash
make run
```

This builds the pinned Docker image, runs the full test suite (156 tests, including property-based invariant tests), then runs the end-to-end evaluation. The evaluation covers an invariant pass, a determinism check, a benchmark on held-out seeds and unseen random worlds, and a head-to-head tournament. Results go to `reports/report.html` and `reports/report.json`. The HTML report is self-contained and written for non-specialists: how the agent decides (a layered diagram), a step-by-step flash crash, what it does in each kind of market, and the safety checks. Comparisons with baseline strategies are kept in `report.json` and below. To stay under the 3-minute budget, `make run` uses a smaller sample (8 held-out seeds, 16 unseen worlds, 3 tournament seeds) and takes about 1.5 minutes on a 2-core machine. The full evaluation behind the numbers below is `uv run --frozen mm run`.

Without Docker (needs [uv](https://docs.astral.sh/uv/)):

```bash
uv run --frozen pytest -q          # tests
uv run --frozen mm run             # full evaluation (20 holdout seeds x 8 scenarios + 60 unseen worlds)
uv run --frozen mm calibrate       # parameter search on TRAIN seeds only
uv run --frozen mm serve           # JSON-lines bridge for an external harness
uv run --frozen mm ws ws://host/agent   # the same bridge over a WebSocket, with reconnects
uv run --frozen mm demo            # live dashboard: watch the agent trade, trigger a crash
```

## Live demo

```bash
uv run --frozen mm demo
```

This opens a dashboard in the browser at `http://127.0.0.1:8000`. It runs the same simulator and agent we test, live, at 2 to 50 steps a second. The page shows the price with our buy and sell quotes, our trades, the order book with our orders highlighted, position against its limit, P&L, the danger (toxicity) score, and the agent's current mode. A log explains each change of behaviour in plain English. The buttons trigger a flash crash, a price spike or a wave of informed traders. It uses only the standard library and needs no internet connection.

## Execution flow

```
 every step t
 ┌──────────────────────────────────────────────────────────────────────────────┐
 │ 1. hidden true value moves   (random walk + jumps + regimes + scheduled shocks)  │
 │ 2. fast traders act          (snipers hit any quote left stale by step 1)        │
 │ 3. other flow acts, seeded random order                                          │
 │      noise · informed · momentum · spoofer · background liquidity               │
 │ 4. market-making agents act, seeded random order                                 │
 │      MarketView ──► AdaptiveMarketMaker.on_event ──► RiskManager.filter ──► Exchange │
 │ 5. mark to true value, record, check invariants (audit mode)                     │
 └──────────────────────────────────────────────────────────────────────────────┘

 AdaptiveMarketMaker.on_event(view)
   strip own orders from book ─► estimators (EWMA vol, jump detector, flow imbalance,
   VPIN, own-fill markouts, learned fill curve A·e^(−kδ)) ─► fair value (size-capped
   microprice; held consistent with the visible side of a one-sided book) ─► toxicity ∈ [0,1]
   ─► Avellaneda–Stoikov reservation price + spread (learned k), widened by toxicity /
      jumps / missing book ─► diff against resting orders (keeps queue priority)
   ─► RiskManager gate
```

## Repository map

| Path | What it is |
|---|---|
| `src/mm/core/types.py` | Integer value types: prices in ticks, sizes in lots, cash in 1/100 tick. Actions: Place / Cancel / CancelAll / Take |
| `src/mm/book/order_book.py` | Price-time priority limit order book, self-trade prevention, structural invariant checker |
| `src/mm/exchange/matching.py` | Order entry, fills, accounts, maker rebate / taker fee, audit mode (no double fills) |
| `src/mm/sim/` | True-value process, scripted participants, scenario loader, deterministic engine |
| `src/mm/agent/interface.py` | `MarketView` and the `Agent` protocol: the only thing an agent sees |
| `src/mm/agent/estimators.py` | Online estimators: EWMA vol, jump detector, flow imbalance, VPIN, markouts, learned fill curve |
| `src/mm/agent/quoting.py` | Avellaneda–Stoikov maths plus toxicity extensions |
| `src/mm/agent/risk.py` | Risk gate: hard inventory bound, kill switch (loss + drawdown), bands, sanity checks |
| `src/mm/agent/market_maker.py` | The adaptive agent |
| `src/mm/agent/baselines.py` | Fixed-spread and plain Avellaneda–Stoikov baselines (same risk gate) |
| `src/mm/adapters/jsonl.py` | stdin/stdout JSON-lines bridge for external harnesses |
| `src/mm/metrics/stats.py` | Sharpe, drawdown, markouts, bootstrap confidence intervals |
| `src/mm/pipeline.py`, `report.py`, `cli.py` | `mm run` pipeline and HTML report |
| `src/mm/live/` | `mm demo` dashboard, agent telemetry and plain-English narration |
| `configs/scenarios/*.toml` | calm, trending, toxic, jumpy, flash_crash, regime_mix, spoofing, thin_book |
| `tests/unit`, `tests/invariants`, `tests/adversarial` | Unit, property-based invariant and adversarial suites |
| `docs/ai-audit.md` | AI assistance audit log |
| `docs/DEFENSE.md` | Design rationale, maths and change recipes |

## Headline results (held-out seeds, from `mm run`)

| World | Agent | Mean P&L | Sharpe | Max drawdown |
|---|---|---:|---:|---:|
| 60 unseen random worlds | **Adaptive (ours)** | **18,127** | **11.1** | **1,206** |
| | Plain Avellaneda–Stoikov | 4,010 | 4.0 | 2,093 |
| | Fixed spread | −5,276 | 0.0 | 10,947 |
| Empty market (20 seeds) | **Adaptive (ours)** | **36,940** | **17.8** | 625 |
| | Plain Avellaneda–Stoikov | 8,364 | 11.3 | 486 |
| Flash crash (20 seeds) | **Adaptive (ours)** | 10,689 | **7.5** | **2,341** |
| | Fixed spread | 12,252 | 2.2 | 4,850 |

P&L is in ticks·lots, marked to the hidden true value. The full table, with 95% bootstrap intervals for every scenario, is in the report and in `SUBMISSION.md`.

In a shared book over 90 tournament rounds, ours has the best mean Sharpe (4.7) and the most wins (39). Decision latency is p50 51 µs, p99 80 µs.

**Where it loses:** in calm, trending and toxic markets it trails plain Avellaneda–Stoikov by 3–10% of P&L, because it pays for protection it does not need there. Several copies of our agent in one thin book herd on each other's quotes and earn less; all copies still stay within their limits. Both are measured in `docs/DEFENSE.md` (§2.7–2.8), along with ideas that were tried and not kept (GLFT quoting, separate fill curves for calm and toxic periods).

## Plugging into an external tournament

`mm serve` reads one JSON market snapshot per line on stdin and writes one line of actions to stdout. The protocol is documented at the top of `src/mm/adapters/jsonl.py`. Malformed input is answered with `cancel_all` and never crashes the process. Any Python harness can also import `mm.agent.market_maker.AdaptiveMarketMaker` directly and call `on_event(MarketView)`.

If the venue can reply before it has processed our previous orders or cancels, run `mm serve --async-venue`. Every order then carries a client id (`cid`). Until the venue confirms it (through `acks`, or `cid` echoed in `open_orders` or `my_fills`), the risk gate counts it as open, and cancelled orders keep counting until they leave `open_orders`. That way the position limit holds against what the venue will eventually do, not just its last snapshot. Unconfirmed orders expire after `--ack-timeout` messages (default 10), which is the stated latency assumption.

Live streams work in either form. A message can be a full snapshot, or a change message (`"deltas"`) that updates the bridge's own copy of the book. Position and cash may be left out of change messages; the bridge then derives them from our fills. If `seq` numbers skip, the book may be wrong, so the bridge cancels everything and answers `"need_snapshot": true` until a full snapshot arrives. For feeds faster than the agent, `mm serve --conflate` applies every queued message but decides once on the newest state. No trade is lost: the reply's `covers` says how many messages it answered. On a test burst of 20,000 change messages, plain mode answered every message in about 1 s, and conflation answered them all in 60 decisions.

For a WebSocket venue, `mm ws <url>` runs the same `Session` over the socket. Each WebSocket message is one JSON message, and `--hello '<json>'` sends a login or subscribe message on every connect. On an abnormal disconnect it reconnects with backoff. Its first message after reconnecting is `cancel_all` with `need_snapshot`, and it refuses to quote until a full snapshot arrives. A normal close from the venue ends the run.

## Reproducibility

- **Python dependencies:** pinned in `uv.lock`; every install uses `--frozen`.
- **Docker images:** the base image and uv are pinned by sha256 digest.
- **Simulation:** each run is fully determined by its seed. Every component draws from its own `numpy.random.SeedSequence` child stream, and `mm run` verifies that a repeated run reproduces a byte-identical fill log.
- **Seed separation:** training seeds (0–9) are used only by `mm calibrate`. Every reported number uses held-out seeds (1000+) or randomly generated worlds the agent was never tuned on.

# Defense Guide

How the system works, why each choice was made, likely panel questions with answers, and how to change things live. Read this alongside the code; every section names the file to open.

---

## 1. The one-minute pitch

> "A market maker earns the spread but loses to two things: inventory risk and adverse selection. My agent prices with Avellaneda–Stoikov, shifting both quotes away from inventory it doesn't want. On top of that it measures toxicity two ways. VPIN tells it when flow is one-sided. Markouts on its own fills tell it whether it's been picked off. Toxicity widens its spread and shrinks its size. It also learns from the public tape how quickly a quote gets filled at each distance from fair, and sets its spread from that. Every order passes a risk gate that the strategy can't bypass, and that gate *guarantees* the position limit even if every resting order fills. I built a deterministic exchange simulator with hostile traders to prove it. On 60 random worlds it never saw, it gets nearly 3× the Sharpe of plain A-S, while a fixed spread loses money, and 156 tests check the invariants on every step."

---

## 1b. Live demo script (about 3 minutes)

Start it before you walk in: `uv run mm demo` (it works offline). The **Reset** button gives a fresh market at any time.

1. **Normal quoting (30 s).** "Blue is our buy price, orange our sell price. Each round trip earns the gap. The dashed line is the true price: the agent never sees it, but we can, so you can see when the agent is wrong."
2. **Informed traders (45 s).** Press **Informed traders**. "These traders know the true price. Watch the danger score: it crosses 0.25, the badge turns to *Toxic flow*, the spread widens and the size drops. The log says why." Point at the log line.
3. **Flash crash (60 s).** Press **Flash crash**. "The true price drops 120 ticks in one step. The agent sees a sudden move, doubles its spread, and keeps quoting wide while the book is one-sided. The position stays inside the red lines because the safety gate checks every order against the worst case." Then the rebound: quotes come back.
4. **Close (15 s).** "Every number here comes from the same code the tests and benchmarks run. The report shows the same crash step by step." Open `reports/report.html`, section 2.

If asked "is this scripted?": no. The buttons only change the market; the agent's reaction is computed live, and Reset with another seed gives a different market.

---

## 2. The maths, step by step (`src/mm/agent/quoting.py`)

### 2.1 Setup
- The mid price `s` moves like Brownian motion with volatility `σ` (ticks per √step).
- We hold `q` lots. We're risk-averse with coefficient `γ`.
- A quote placed `δ` ticks from the mid gets filled at rate `λ(δ) = A·e^(−kδ)`. Further away means fewer fills; `k` says how fast fills dry up.

### 2.2 Reservation price
If you're long `q`, you value the asset *less* than the mid, because holding it is risky:

```
r = s − q·γ·σ²·τ
```

- `q·σ²·τ` is the variance of your inventory's value over horizon `τ`.
- `γ` converts that variance into a price penalty.
- **Effect:** when long, both quotes shift down. The bid becomes less attractive (you buy less) and the ask more attractive (you sell more). Inventory mean-reverts with no explicit "dump" logic.

### 2.3 Optimal spread
```
δ_bid + δ_ask = γσ²τ + (2/γ)·ln(1 + γ/k)
```

- **First term:** a volatility premium. Riskier markets get wider quotes.
- **Second term:** a monopoly-pricing term from the fill-rate curve. If fills drop off fast (large `k`), quote tight. As `γ → 0` it tends to `2/k`.
- **`k` is learned, not fixed** (§2.7). In the empty market it learns k ≈ 0.2, so the agent quotes about five times wider than the textbook k = 1 would, and earns that edge.

### 2.4 Why a *rolling* τ
The original paper has a terminal time `T`, so the horizon is `T − t` and shrinks during the day. A continuous market has no close, so we use a constant `τ = 30` steps. That gives a stationary policy, which makes it testable and reproducible.

### 2.5 Our extensions (and why each one exists)

| Extension | Formula | Threat it answers |
|---|---|---|
| Toxicity widening | `δ *= 1 + κ·tox` | informed flow |
| Size cut | `size *= 1 − 0.7·tox` | informed flow: smaller exposure per fill |
| Flow skew | `fair += 0.25·imb·σ` | short-term order-flow momentum |
| One-side widening | `δ_ask += 0.5·σ·max(imb,0)` | aggressive buyers lift our ask |
| Jump cooldown | `δ *= 2` for 20 steps after a 4σ move | snipers, crashes |
| Size-capped microprice | touch sizes capped at 10 lots | spoofing |
| Own-order stripping | remove our own size from the book before any estimate | chasing our own quotes (feedback loop) |
| Stale widening | widen by 60% per step without a two-sided external book (capped at 20 steps) | thin or broken books |
| One-sided fair anchor | with only asks visible, `fair ≤ best ask − h`; with only bids, `fair ≥ best bid + h` (h = usual external half-spread) | a stale fair price quoting through the only side left |
| Min half-spread 2 ticks | floor | calibration found the A-S formula alone quotes too tight to cover adverse selection |

### 2.6 Toxicity (`src/mm/agent/market_maker.py: toxicity`)
```
tox = 0.5 · max(0, VPIN − 0.45)/(1 − 0.45)  +  0.7 · adverse/(adverse + 1)        (clipped to [0,1])
```

- **VPIN** (`estimators.py: Vpin`): split traded volume into equal buckets of 20 lots and score each bucket `|buy − sell| / 20`. VPIN is the mean over the last 10 buckets. Random flow scores about 0.3–0.4 at this bucket size, which is why the baseline is 0.45. One-sided informed flow pushes it towards 1.
- **Markout** (`estimators.py: MarkoutTracker`): for each of our fills, `side × (mid 10 steps later − fill price)`. If that average turns negative, the people trading with us know where the price is going. This is the most direct measure of adverse selection *against us*.

### 2.7 Learning the fill curve (`estimators.py: FillRateModel`)
A-S assumes a quote at distance δ from fair is filled at rate `λ(δ) = A·e^(−kδ)`. A fixed `k` is a guess about the market, so we measure it.
- **Data:** the public tape, not our own fills. By price priority, a buy that traded at fair + d or higher would have filled a sell quote of ours at fair + d. So each step, per side, the furthest distance aggressive traders reached tells us, for *every* d at once, whether a quote there would have been hit. Our own fills would only ever probe the two distances we happened to quote.
- **Fit:** per whole-tick distance, an exponentially decayed hit rate p (half-life 1,500 steps); `λ = −ln(1 − p)`; a weighted least-squares line through `(d, ln λ)` gives `−k` as slope and `ln A` as intercept. Refit every 25 steps, bounded to k ∈ [0.2, 5], and the prior (`k = 1`) is kept until at least 3 distances have data.
- **Cost:** about 5 µs per decision (lazy decay: new observations get a growing weight instead of shrinking every bucket).
- **What it learned (seed 3):** calm k ≈ 0.68, toxic 0.65, jumpy 0.68, empty market 0.20 (at the bound).

**What I tried and didn't keep: GLFT.** Guéant–Lehalle–Fernandez-Tapia (2013) give an infinite-horizon closed form: skew `w = √(σ²γ/(2kA)·(1+γ/k)^(1+k/γ))` per lot, half-spread `(1/γ)ln(1+γ/k) + w/2`. It's in the code (`QuoteParams(model="glft")`, `quoting.py: glft`). On training seeds, with the learned (k, A), its best γ scored 1.117 against 1.154 for A-S plus the same learned k, and with a fixed k it scored below our old agent. On held-out seeds the two tied (1.139 vs 1.144). It adds a parameter (A) and no gain, so A-S stays.

**How these changes were chosen.** Every candidate ran on training seeds 0–9 and 10 training random worlds (500–509). The pick was fixed *before* the held-out run, which happened once: 20 held-out seeds plus 30 unseen random worlds (10,000+). Score = mean over markets of ½·Sharpe/base + ½·P&L/|base|. Held-out result: 1.144 against the previous agent's 1.000. Unseen-world P&L went from 7,114 to 15,806 and Sharpe from 8.1 to 11.1, with lower drawdown. Empty-market P&L tripled. The cost was 5–10% of P&L in toxic, trending and jumpy markets. (The published benchmark now uses 60 unseen worlds, 10,000–10,059, for a tighter interval: 18,127 [14,298, 22,209].)

**Can a rival game the learning?** Tested (`tests/adversarial: BookWalker`). A trader who sweeps deep through the book to print far-away trades does lower our learned k (0.69 → 0.31), so we quote wider, but they're the one paying that spread: on held-out seeds our P&L rose from 19.8k (fixed k) to 27.1k. The dangerous direction is k pushed *up* (tighter quotes). A trader who only ever trades at the touch barely moved it (0.96), and a test pins k at its upper bound and checks every quote still sits at least the 2-tick floor from the reservation price.

**Also tried, not kept:** separate fill curves for toxic and calm periods (scores 0.989–0.997; the toxic-market gap isn't a fill-curve problem).

### 2.8 Copies of ourselves in one book (self-play)
Held-out seeds × all markets + 10 unseen worlds, our agent's copies sharing one book:

| Setup | Our copies' total P&L | Kill-switch trips |
|---|---|---|
| Solo | 14.3k | 4 |
| 2 copies | 5.9k | 16 |
| 3 copies | 4.4k | 37 |

Part of this is simply competition: the same customer flow split more ways at tighter spreads. The rest is **herding**: in thin markets each copy's fair value comes from the other's quotes (we strip our own orders, not a rival's), so they drift together. In the empty market our fair-value error goes from 3 ticks alone to 14 with one copy. Limits still hold (`test_copies_of_ourselves_in_one_book_stay_inside_limits`), and the kill switch does its job. The pre-change agent herded worse (two copies *lost* 2.6k in the empty market; now they make 10.2k).

I tried a Glosten–Milgrom-style fix: fair pulled only partly toward the book and pushed by net aggressive flow. It made the empty market worse on training seeds, so it isn't in. The honest answer for the panel: against rivals who price off the same book, the next step is a fair value that leans on trades rather than quotes, which needs more than two days to validate.

---

## 3. The risk gate (`src/mm/agent/risk.py`) — the strongest thing to defend

**Why a separate gate?** Strategy code changes often; the gate rarely does. Every action passes through `RiskManager.filter`, so a strategy bug cannot breach a limit. The property test feeds it *random hostile action lists* and checks the invariants.

**The inventory invariant.** A naive check is `|q| ≤ L`. It's wrong, because resting orders can fill *after* you check. The gate enforces the worst case instead:

```
q_hi + open_buys  ≤  L          (q_hi = position if every buy IOC fills)
q_lo − open_sells ≥ −L          (q_lo = position if every sell IOC fills)
```

Fills move along these constraints and can never violate them. A buy fill raises `q` by `f` and lowers `open_buys` by `f`, so the sum is unchanged. That's why |q| ≤ L holds after **every** event, not just at decision time.

**Orders in flight (real venues).** Our simulator confirms every order and cancel within the same step, so `open_orders` is always exact. A real venue isn't: an order we've sent may not show up yet, and an order we've cancelled can still fill before the cancel lands. Either way the inequality above could be broken while every snapshot looks fine. Two additions close this:
- `MarketView.in_flight`: orders sent but not yet confirmed. The gate counts them like resting orders, but they can't be cancelled yet.
- `RiskLimits(instant_cancels=False)`: a cancelled order keeps using headroom until the venue confirms the cancel. A cancel-and-replace can therefore shrink our quote for one step, but it can never double our exposure.

`mm serve --async-venue` turns on both: every order carries a client id, and it stays in flight until the venue acknowledges it, or until `--ack-timeout` snapshots pass (the stated latency assumption). The property test generates in-flight orders and late cancels, and mutation testing confirms it fails if the gate ignores either one.

**Kill switch.** It has two legs. An absolute loss limit (P&L ≤ −2,500) protects capital at the start. A drawdown limit (4,000 below peak) stops a profitable agent from giving everything back. After it trips, the gate passes only cancels and IOCs that move towards flat, and it can never cross through zero.

---

## 4. The simulator (`src/mm/sim/`)

- **Why discrete steps?** Determinism, speed, and simplicity. Ordering inside a step encodes latency: snipers act *first*, before we can re-quote, so stale quotes are punished exactly as with real latency.
- **Why a hidden true value?** It lets us measure adverse selection exactly (markouts against the truth) and lets informed traders exist.
- **Separate RNG streams** (`SeedSequence.spawn`): adding a participant doesn't change any other participant's randomness, which makes comparisons between agents fair.
- **Integer accounting:** prices in ticks, sizes in lots, cash in 1/100 tick. Conservation (`Σ position = 0`, `Σ cash + fees = 0`) is asserted *exactly* every step. With floats you can't do that.

---

## 5. Likely questions and answers

**Q: Why Python if markets need speed?**
In a discrete-step tournament, results come from strategy, not nanoseconds. The decision time is *measured*: p50 51 µs, p99 80 µs. The profile shows agent logic at about 55% of a step and snapshot building at about 17%. Those pieces sit behind narrow interfaces, so they're the ones to port to Rust via PyO3.

**Q: Isn't calibrating parameters overfitting?**
Calibration only sees training seeds 0–2. Every reported number uses held-out seeds 1000+, plus 60 *randomly generated worlds* whose parameters (volatility, jumps, fees, flow mix) are sampled from wide ranges. The agent beats both baselines there, which is the generalization test. The calibration landscape was also flat (1.66–1.72), so results don't hinge on a lucky point. Later changes (the learned fill curve, the one-sided anchor) were chosen the same way: training seeds only, then a single held-out run (§2.7).

**Q: The fixed-spread baseline makes more raw P&L in some scenarios. Why is yours better?**
It sits at its 50-lot limit with an average |inventory| of about 25–36 lots. It's warehousing directional risk, not making markets. Its drawdowns are 2–14× ours, and in unseen worlds it loses money on average (−5,276). Risk-adjusted, ours wins everywhere.

**Q: Where does your agent lose?**
Plain A-S makes more P&L in calm (3%), trending (7%) and toxic (10%) markets: our defences, and the wider spreads the learned fill curve picks, cost volume there. That's an insurance premium: in unseen worlds it buys 4.5× the P&L and 2.8× the Sharpe of plain A-S, with lower drawdown.

**Q: What if the tournament ranks on raw P&L?**
Raise `base_size` and lower `min_half_spread` (see §6). The risk gate keeps any setting safe. It's a dial, not a rewrite.

**Q: How do you know there are no double fills?**
In audit mode the exchange records every order's size and filled quantity and raises on overfill or on a fill after a cancel. A property test drives random multi-owner order flow and checks that every order ends in exactly one state: resting with the correct remainder, fully filled, or cancelled.

**Q: How is it deterministic?**
Seeded `SeedSequence` streams, a seeded agent order within each step, and no wall-clock dependence in the logic. `mm run` hashes the complete fill log twice and compares.

**Q: What happens if the market data is garbage?**
`MarketView.sanity_issues()` catches NaN, infinity, non-positive sizes, unordered or crossed books. The agent then sends `CancelAll` and nothing else. A property test fuzzes this.

**Q: Your simulator confirms orders instantly. What about a real venue with latency?**
An order we've sent but that isn't confirmed yet can still fill, and so can one we've cancelled but whose cancel hasn't landed. The gate counts both against the limit (`in_flight`, `instant_cancels=False`), so the guarantee holds against what the venue will eventually do. `mm serve --async-venue` does the bookkeeping with client ids. The cost is that quotes shrink for a step after a cancel-and-replace.

**Q: What if the data arrives as a live stream, not a file?**
`mm serve` is a streaming loop: it reads a line, answers it, flushes, and waits for the next one. The estimators are O(1) with bounded memory, so a feed that runs for days doesn't slow it down. It accepts full snapshots or change feeds (`"deltas"`), and keeps its own copy of the book for the latter. A gap in `seq` means our book may be wrong, so it cancels everything and asks for a snapshot (`need_snapshot`). For a feed faster than we can decide, `--conflate` applies every queued message and then decides once; trades from skipped messages still reach VPIN. Measured: 20,000 change messages took about 1 s answered one by one, and conflation covered them in 60 decisions.

**Q: What if the harness talks WebSocket?**
`uv run mm ws ws://host/agent --hello '{"op":"login",...}'`. Transport is a thin layer around the same `Session`, so the agent and risk gate don't change. On a disconnect, our orders may have filled while we were away, so after reconnecting it first sends `cancel_all` and refuses to quote until a full snapshot arrives. On the venue side we'd also ask for cancel-on-disconnect. Pings are answered by the `websockets` library. If Yubi uses different field names, `run_ws` takes `translate_in` / `translate_out` functions: one mapping, with no change to the agent.

**Q: Why doesn't the report compare you with other strategies?**
It's written for people who want to know what our agent does. The comparisons exist and are reproducible: they're in `report.json`, `SUBMISSION.md` §6 and the README. On unseen markets the agent has nearly 3× the Sharpe of plain Avellaneda–Stoikov, and a fixed spread loses money.

**Q: What if the order book's rules change, say to pro-rata matching?**
Only `src/mm/book` and `src/mm/exchange` change. The agent sees a `MarketView` and returns actions; it never touches the book. The money-balance and no-double-fill tests still apply; only the price-time priority and self-trade tests describe our particular rules.

**Q: How does a self-trade get handled?**
Cancel-resting self-trade prevention: an incoming order never matches its owner's resting order. The resting order is cancelled instead (`order_book.py: match`).

**Q: Why does the agent strip its own orders from the book?**
Otherwise the microprice would include our own quotes. We'd chase ourselves, and fair value would drift towards wherever we'd quoted.

**Q: What breaks at 10× scale?**
The per-step Python loop. Use a Rust core (book, gate, quoting), incremental book diffs instead of full snapshots, and one process per instrument with no shared state. Estimators are O(1) and memory is bounded.

---

## 6. Change it live (recipes)

| Ask | Where | Change |
|---|---|---|
| "Tighter position limit, say 20" | `src/mm/agent/risk.py: RiskLimits.max_position` | `= 20`; run `uv run pytest tests/invariants` |
| "More aggressive, for P&L" | `src/mm/agent/quoting.py: QuoteParams` | `base_size = 8`, `min_half_spread = 1.5` |
| "More defensive" | same | `tox_widen = 3.0`, `jump_mult = 3.0` |
| "Add a fee of 0.5 tick" | `configs/scenarios/*.toml` | `[fees] taker_fee = 50` (units are 1/100 tick) |
| "New scenario" | copy a `.toml` in `configs/scenarios/` | `mm run` picks it up automatically |
| "Make the sniper faster or smarter" | `toxic.toml` / `jumpy.toml` | lower `edge`, raise `max_size` |
| "A trader who only sells" | `tests/adversarial/test_adversarial.py: OneSidedSweeper` | already exists; copy the pattern |
| "Turn off toxicity to compare" | `MMConfig(use_toxicity=False)` | `naive_as` is this plus a fixed k and no one-sided anchor |
| "Use a fixed k instead of learning it" | `MMConfig(learn_fill_rate=False)` | k then comes from `QuoteParams.k` |
| "Try GLFT instead of A-S" | `MMConfig(quote=QuoteParams(model="glft"))` | §2.7 has the comparison |
| "Re-tune after a change" | `uv run mm calibrate` | uses training seeds only |
| "Plug into our harness" | `uv run mm serve` | JSON lines; protocol at the top of `src/mm/adapters/jsonl.py` |
| "The feed sends book changes, not snapshots" | nothing to change | send `{"seq", "deltas": {"bids": [[p, q]], ...}}`; qty 0 removes a level |
| "Connect to our WebSocket" | `uv run mm ws <url> --hello '<login json>'` | add `--async-venue` if acks come late |
| "Our field names are different" | `src/mm/adapters/ws.py: run_ws(translate_in=...)` | map their message to ours in one function |
| "The feed is faster than the agent" | `uv run mm serve --conflate` | decides once per backlog; reply says `covers: n` |
| "Our venue has latency / async acks" | `uv run mm serve --async-venue --ack-timeout N` | unconfirmed orders and cancels count against limits until acknowledged |

After any change: `uv run pytest -q` (about 20 s), then `uv run mm run --seeds 8 --random-worlds 16` (about 30 s).

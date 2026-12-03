# AI Assistance Audit Log

Tool used throughout: **Claude Code (Claude Opus 5.5)** as a pair-programmer. Every entry below is a real defect the AI introduced, how it was caught, the diagnosis, and the fix.

## 1. Risk gate under-counted worst-case inventory after an IOC (caught in self-review, Dec 3)

**Flawed logic.** The first version of `RiskManager.filter` (`src/mm/agent/risk.py`) tracked a single post-trade position `q`. When it admitted a `Take` (immediate-or-cancel order), it assumed the IOC would **fill completely** and updated `q` to that value before sizing the remaining orders.

**Why it is wrong.** Assuming a full fill is conservative for one side only. For a buy IOC, a full fill gives the highest reachable position, which is right for the **buy** constraint `q + open_buys <= L`. But the **sell** constraint `q - open_sells >= -L` needs the *lowest* reachable position, and that happens when the IOC fills **nothing**. Example with L = 50 and q = -45: a buy IOC for 10 moves the assumed q to -35, so a sell quote of 15 looks allowed. If the IOC finds no liquidity, q stays at -45, and the resting sell of 15 can fill to -60, breaking the hard limit.

**Fix.** Track two bounds: `q_hi` (every buy IOC fills) and `q_lo` (every sell IOC fills). Buy headroom is checked against `q_hi`, sell headroom against `q_lo`, and the kill-switch reduce-only rule uses the same bounds, so a sequence of IOCs can never cross through flat. A hypothesis property test (`tests/invariants/test_risk_properties.py`) feeds the gate random positions, open orders and hostile action lists. It asserts that the worst-case position stays within the limit under *every* subset of IOC outcomes, so this class of bug can't come back unnoticed.

**Verified by mutation test.** We put the bug back in a scratch copy of the gate (sell headroom computed from `q_hi`), and the property test failed on exactly the `q_lo - open_sells >= -L` assertion.

## 2. Kill switch could never fire once the agent was in profit (caught by a failing test, Dec 3)

**Flawed logic.** The AI's first kill switch compared mark-to-market P&L against a fixed loss floor (`pnl <= -max_loss`), measured from zero.

**How it was caught.** `test_kill_switch_trips_and_only_flattens` runs the flash-crash scenario with a tight limit and asserts that the switch trips. It failed. By step 1,500 the agent had already banked about 10,000 ticks·lots of spread, so a crash that took back several thousand never pushed P&L below zero, let alone below `-max_loss`.

**Diagnosis.** A loss limit measured from inception protects capital only at the very start of a run. After that, an agent can give back almost all of its profit with no circuit breaker. Real risk desks pair an absolute loss limit with a **drawdown-from-peak** limit.

**Fix.** `RiskManager.update_kill` now tracks the running P&L peak and also trips when `peak - pnl >= max_drawdown`. New tests cover both paths: a deterministic unit test where the switch trips while the agent is still in profit, and the flash-crash test, which checks that the switch trips, that every later action only reduces the position, and that no new quotes are placed.

## 3. Kill-switch flattening ignored resting orders (caught by Hypothesis, Dec 3)

**Flawed logic.** After fixing entry 1, the AI wrote the kill-switch branch of the gate as `room = q_lo` for a reduce-only sell IOC. That stops the trade crossing through flat, but it *replaced* the worst-case headroom check (`L + q_lo − open_sells`) instead of adding to it.

**How it was caught.** On a later run, the property test `test_gate_invariants` found a counterexample on its own. Starting state: position +1 with 51 lots of resting sells, exactly at the worst-case bound (1 − 51 = −50). With the kill switch on, a 1-lot sell IOC was allowed, so the worst case became −51.

**Why the normal agent never hit it.** `_flatten` always sends `CancelAll` first. But the gate promises the bound for *any* action list, so it was a real defect in the safety layer.

**Fix.** When killed, the reduce-only limit is applied *in addition to* the worst-case headroom: `room = min(L + q_lo − open_sells, q_lo)`, and the same for buys. The failing case and entry 1's case are now pinned as explicit `@example` regressions, so they run on every test run regardless of what Hypothesis samples.

**Lesson.** Random property testing found what two rounds of review missed. A fix for one case (entry 1) introduced a gap in a neighbouring branch.

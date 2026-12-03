"""Performance metrics for one agent in one simulation run, plus cross-run statistics.

Conventions:
  * P&L is marked to the hidden true value (the fairest yardstick), in ticks*lots.
  * Sharpe is per run: mean(step P&L) / std(step P&L) * sqrt(steps)  -- an information
    ratio over the run horizon; it rewards steady spread capture over lucky inventory bets.
  * Markout_h = side * (true_value[t+h] - fill_price), ticks per lot, volume weighted.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from mm.sim.engine import AgentRecord, SimResult

MARKOUT_HORIZONS = (1, 5, 20)


@dataclass(frozen=True)
class RunMetrics:
    scenario: str
    seed: int
    agent: str
    pnl: float
    sharpe: float
    max_drawdown: float
    mean_abs_inventory: float
    max_abs_inventory: int
    volume: int
    n_fills: int
    edge_at_fill: float  # ticks/lot vs true value at fill time
    markout_1: float
    markout_5: float
    markout_20: float
    fees_paid: float  # ticks*lots (negative = net rebates)
    latency_p50_us: float
    latency_p99_us: float
    rejects: int

    def to_dict(self) -> dict:
        return asdict(self)


def sharpe(pnl: list[float] | np.ndarray) -> float:
    p = np.asarray(pnl, dtype=float)
    if p.size < 3:
        return 0.0
    d = np.diff(np.concatenate([[0.0], p]))
    sd = d.std(ddof=1)
    if sd < 1e-12:
        return 0.0
    return float(d.mean() / sd * np.sqrt(d.size))


def max_drawdown(pnl: list[float] | np.ndarray) -> float:
    p = np.concatenate([[0.0], np.asarray(pnl, dtype=float)])
    peak = np.maximum.accumulate(p)
    return float((peak - p).max())


def markouts(rec: AgentRecord, values: list[float], horizons=MARKOUT_HORIZONS) -> dict[int, float]:
    n = len(values)
    out = {}
    for h in (0, *horizons):
        num = den = 0.0
        for f in rec.fills:
            side = f.side_for(rec.name)
            if side is None:
                continue
            idx = min(n - 1, f.ts + h)
            num += int(side) * (values[idx] - f.price) * f.qty
            den += f.qty
        out[h] = num / den if den else 0.0
    return out


def run_metrics(res: SimResult, agent: str) -> RunMetrics:
    rec = res.records[agent]
    mo = markouts(rec, res.values)
    lat = np.asarray(rec.latency_ns, dtype=float) / 1000.0
    inv = np.abs(np.asarray(rec.inventory))
    return RunMetrics(
        scenario=res.scenario,
        seed=res.seed,
        agent=agent,
        pnl=float(rec.pnl[-1]) if rec.pnl else 0.0,
        sharpe=sharpe(rec.pnl),
        max_drawdown=max_drawdown(rec.pnl),
        mean_abs_inventory=float(inv.mean()) if inv.size else 0.0,
        max_abs_inventory=int(inv.max()) if inv.size else 0,
        volume=rec.volume,
        n_fills=len(rec.fills),
        edge_at_fill=mo[0],
        markout_1=mo[1],
        markout_5=mo[5],
        markout_20=mo[20],
        fees_paid=rec.fees_paid / 100.0,
        latency_p50_us=float(np.percentile(lat, 50)) if lat.size else 0.0,
        latency_p99_us=float(np.percentile(lat, 99)) if lat.size else 0.0,
        rejects=rec.rejects,
    )


def bootstrap_ci(x, n_boot: int = 2000, alpha: float = 0.05, seed: int = 12345) -> tuple[float, float, float]:
    """Mean and percentile-bootstrap (1 - alpha) confidence interval."""
    a = np.asarray(x, dtype=float)
    if a.size == 0:
        return (0.0, 0.0, 0.0)
    if a.size == 1:
        return (float(a[0]), float(a[0]), float(a[0]))
    rng = np.random.default_rng(seed)
    means = rng.choice(a, size=(n_boot, a.size), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(a.mean()), float(lo), float(hi)


def paired_win_rate(a, b) -> float:
    """Share of paired runs (same scenario+seed) where a beats b."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float((a > b).mean()) if a.size else 0.0

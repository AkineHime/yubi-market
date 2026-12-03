"""Parameter calibration on TRAIN seeds only.

Objective (per scenario, relative to the fixed-spread baseline on the same seeds):
    score = 0.5 * Sharpe / Sharpe_fixed + 0.5 * PnL / |PnL_fixed|
averaged over scenarios. Weighting risk-adjusted and raw P&L equally stops the search
from 'winning' by quoting absurdly wide (great Sharpe, no P&L) or by warehousing risk
(great P&L, terrible Sharpe). Reported results always use HOLDOUT seeds and unseen
random worlds, never the seeds searched here.
"""

from __future__ import annotations

import itertools
import statistics as st
from collections import defaultdict

from mm.agent.market_maker import MMConfig
from mm.bench import TRAIN_SEEDS, Job, run_jobs, with_quote

GRID = {
    "k": (0.35, 0.5, 0.7, 1.0),
    "gamma": (0.002, 0.005, 0.01),
    "min_half_spread": (1.0, 1.5, 2.0),
    "tox_widen": (1.0, 3.0),
}


def calibrate(scenarios, seeds=TRAIN_SEEDS[:3], steps: int = 2000, workers: int | None = None,
              grid: dict = GRID) -> list[tuple[float, dict]]:
    keys = list(grid)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]
    base = MMConfig()
    jobs: list[Job] = []
    for sc in scenarios:
        s2 = sc.with_steps(steps)
        for seed in seeds:
            jobs.append(Job(s2, seed, (("fixed", "fixed"),)))
            for i, combo in enumerate(combos):
                jobs.append(Job(s2, seed, (("adaptive", f"cand{i}"),), with_quote(base, **combo)))
    results = run_jobs(jobs, workers)

    fixed = defaultdict(list)
    cand = defaultdict(list)
    for metrics, _ in results:
        for m in metrics:
            (fixed[m.scenario] if m.agent == "fixed" else cand[(m.agent, m.scenario)]).append(m)

    scored = []
    for i, combo in enumerate(combos):
        per_sc = []
        for sc in fixed:
            fs = st.mean(m.sharpe for m in fixed[sc]) or 1e-9
            fp = abs(st.mean(m.pnl for m in fixed[sc])) or 1e-9
            c = cand[(f"cand{i}", sc)]
            per_sc.append(0.5 * st.mean(m.sharpe for m in c) / fs + 0.5 * st.mean(m.pnl for m in c) / fp)
        scored.append((st.mean(per_sc), combo))
    scored.sort(key=lambda x: -x[0])
    return scored

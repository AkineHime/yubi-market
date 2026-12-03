"""End-to-end evaluation pipeline behind `mm run`.

  1. invariant pass   -- every scenario with the exchange audit on (no double fills, cash and
                         position conservation, uncrossed book checked every step) and the
                         agent's position bound checked on every step
  2. determinism      -- the same job twice must give a byte-identical fill log
  3. benchmark        -- each agent alone, named scenarios x HOLDOUT seeds + unseen random worlds
  4. tournament       -- all agents in the same book, head to head
  5. showcase series  -- equity & inventory paths for the report charts
"""

from __future__ import annotations

import platform
import statistics as st
import time
from collections import defaultdict

import numpy as np

from mm.bench import AGENT_KINDS, HOLDOUT_SEEDS, Job, make_agent, run_job, run_jobs, solo_jobs, tournament_jobs
from mm.metrics.stats import bootstrap_ci, paired_win_rate
from mm.sim.engine import Simulation
from mm.sim.scenario import load_all, random_scenario

RANDOM_LABEL = "unseen_random"
METRICS = ("pnl", "sharpe", "max_drawdown", "mean_abs_inventory", "max_abs_inventory",
           "edge_at_fill", "markout_20", "volume")


def _summarise(metric_rows) -> dict:
    by = defaultdict(list)
    for m in metric_rows:
        key = RANDOM_LABEL if m.scenario.startswith("random-") else m.scenario
        by[(key, m.agent)].append(m)
    out: dict = {}
    for (sc, agent), rows in by.items():
        d = {"n": len(rows)}
        for k in METRICS:
            mean, lo, hi = bootstrap_ci([getattr(r, k) for r in rows])
            d[k] = {"mean": mean, "lo": lo, "hi": hi}
        out.setdefault(sc, {})[agent] = d
    # paired comparisons: adaptive vs each baseline, same scenario + seed
    for sc in out:
        pairs = defaultdict(dict)
        for (s2, agent), rows in by.items():
            if s2 == sc:
                for r in rows:
                    pairs[(r.scenario, r.seed)][agent] = r
        for base in AGENT_KINDS[1:]:
            ok = [p for p in pairs.values() if "adaptive" in p and base in p]
            if ok:
                out[sc]["adaptive"][f"sharpe_win_rate_vs_{base}"] = paired_win_rate(
                    [p["adaptive"].sharpe for p in ok], [p[base].sharpe for p in ok])
                out[sc]["adaptive"][f"pnl_win_rate_vs_{base}"] = paired_win_rate(
                    [p["adaptive"].pnl for p in ok], [p[base].pnl for p in ok])
    return out


def _downsample(xs, n=300):
    if len(xs) <= n:
        return list(xs)
    idx = np.linspace(0, len(xs) - 1, n).round().astype(int)
    return [xs[i] for i in idx]


def full_run(n_seeds: int = 20, n_random: int = 30, tour_seeds: int = 5, steps: int | None = None,
             workers: int | None = None, log=print) -> dict:
    t_start = time.perf_counter()
    scenarios = load_all()
    seeds = HOLDOUT_SEEDS[:n_seeds]
    randoms = [random_scenario(10_000 + i) for i in range(n_random)]
    report: dict = {"meta": {
        "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "holdout_seeds": [seeds[0], seeds[-1]], "n_seeds": len(seeds),
        "n_random_worlds": n_random, "scenarios": [s.name for s in scenarios],
        "steps": steps or {s.name: s.steps for s in scenarios},
    }}

    # 1. invariant pass ----------------------------------------------------------
    log("[1/5] invariant pass (exchange audit + agent position bounds, every step)")
    inv_jobs = [Job(sc.with_steps(steps) if steps else sc, seeds[0], tuple((k, k) for k in AGENT_KINDS),
                    None, True) for sc in scenarios + randoms[:5]]
    checks, violations = 0, []
    for job in inv_jobs:
        agents = [make_agent(k, n) for k, n in job.agents]
        res = Simulation(job.scenario, agents, job.seed, check_invariants=True).run()
        checks += res.invariant_checks
        for a in agents:
            lim = a.risk.limits.max_position
            worst = max(abs(x) for x in res.records[a.name].inventory)
            if worst > lim:
                violations.append(f"{job.scenario.name}/{a.name}: |inventory| {worst} > {lim}")
    report["invariants"] = {"step_checks": checks, "runs": len(inv_jobs), "violations": violations}
    if violations:
        raise SystemExit("INVARIANT VIOLATION: " + "; ".join(violations))

    # 2. determinism -------------------------------------------------------------
    log("[2/5] determinism check")
    j = tournament_jobs([scenarios[0]], [seeds[0]], steps=steps)[0]
    h1, h2 = run_job(j)[1]["fill_hash"], run_job(j)[1]["fill_hash"]
    report["determinism"] = {"identical": h1 == h2, "fill_hash": h1}
    if h1 != h2:
        raise SystemExit("NON-DETERMINISTIC fill log")

    # 3. benchmark ---------------------------------------------------------------
    log(f"[3/5] benchmark: {len(scenarios)} scenarios x {len(seeds)} holdout seeds + {n_random} unseen worlds")
    t0 = time.perf_counter()
    res = run_jobs(solo_jobs(scenarios, seeds, steps=steps) + solo_jobs(randoms, [seeds[0]], steps=steps), workers)
    rows = [m for ms, _ in res for m in ms]
    bench_secs = time.perf_counter() - t0
    report["benchmark"] = _summarise(rows)
    total_steps = sum(extra["steps"] for _, extra in res)
    lat = [m for m in rows if m.agent == "adaptive"]
    report["performance"] = {
        "runs": len(res), "sim_steps": total_steps, "wall_seconds": bench_secs,
        "adaptive_latency_p50_us": st.median(m.latency_p50_us for m in lat),
        "adaptive_latency_p99_us": st.median(m.latency_p99_us for m in lat),
        "adaptive_latency_p99_worst_us": max(m.latency_p99_us for m in lat),
        "kill_switch_trips": sum(sum(extra["killed"].values()) for _, extra in res),
    }

    # 4. tournament --------------------------------------------------------------
    log("[4/5] tournament: all agents in one book")
    tres = run_jobs(tournament_jobs(scenarios + randoms[:10], seeds[:tour_seeds], steps=steps), workers)
    standings = defaultdict(lambda: {"pnl": [], "sharpe": [], "wins": 0})
    for ms, _ in tres:
        for m in ms:
            standings[m.agent]["pnl"].append(m.pnl)
            standings[m.agent]["sharpe"].append(m.sharpe)
        standings[max(ms, key=lambda m: m.sharpe).agent]["wins"] += 1
    report["tournament"] = {
        "rounds": len(tres),
        "standings": sorted(
            ({"agent": a, "mean_pnl": st.mean(v["pnl"]), "mean_sharpe": st.mean(v["sharpe"]),
              "round_wins": v["wins"]} for a, v in standings.items()),
            key=lambda r: -r["mean_sharpe"]),
    }

    # 5. showcase series ---------------------------------------------------------
    log("[5/5] showcase paths for the report")
    show = {}
    for name in ("flash_crash", "toxic"):
        sc = next(s for s in scenarios if s.name == name)
        sc = sc.with_steps(steps) if steps else sc
        series = {}
        for k in AGENT_KINDS:
            r = Simulation(sc, [make_agent(k)], seeds[0]).run()
            series[k] = {"pnl": _downsample(r.records[k].pnl), "inventory": _downsample(r.records[k].inventory)}
        show[name] = {"seed": seeds[0], "steps": sc.steps, "series": series,
                      "value": _downsample(r.values)}
    report["showcase"] = show
    report["meta"]["total_wall_seconds"] = time.perf_counter() - t_start
    return report

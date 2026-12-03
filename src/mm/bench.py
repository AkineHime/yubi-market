"""Benchmark harness: agents x scenarios x seeds, optionally across processes.

Seed discipline (anti-overfitting):
  TRAIN_SEEDS   -- the only seeds `mm calibrate` may look at
  HOLDOUT_SEEDS -- used for every reported number
  random_scenario(seed) worlds -- never seen during calibration at all
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

from mm.agent.baselines import FixedSpreadMM, naive_as
from mm.agent.market_maker import AdaptiveMarketMaker, MMConfig
from mm.metrics.stats import RunMetrics, run_metrics
from mm.sim.engine import Simulation
from mm.sim.scenario import Scenario

TRAIN_SEEDS = tuple(range(0, 10))
HOLDOUT_SEEDS = tuple(range(1000, 1100))


def make_agent(kind: str, name: str | None = None, config: MMConfig | None = None):
    if kind == "adaptive":
        return AdaptiveMarketMaker(name or "adaptive", config)
    if kind == "naive_as":
        a = naive_as(name or "naive_as")
        return a
    if kind == "fixed":
        return FixedSpreadMM(name or "fixed")
    raise ValueError(f"unknown agent kind {kind!r}")


AGENT_KINDS = ("adaptive", "naive_as", "fixed")


@dataclass(frozen=True)
class Job:
    scenario: Scenario
    seed: int
    agents: tuple[tuple[str, str], ...]  # (kind, name)
    config: MMConfig | None = None  # applied to adaptive agents
    check_invariants: bool = False


def run_job(job: Job) -> tuple[list[RunMetrics], dict]:
    agents = [make_agent(k, n, job.config if k == "adaptive" else None) for k, n in job.agents]
    res = Simulation(job.scenario, agents, job.seed, check_invariants=job.check_invariants).run()
    metrics = [run_metrics(res, a.name) for a in agents]
    extra = {
        "fill_hash": res.fill_hash,
        "wall_seconds": res.wall_seconds,
        "steps": res.steps,
        "killed": {a.name: bool(getattr(getattr(a, "risk", None), "killed", False)) for a in agents},
        "max_position_limit": {a.name: a.risk.limits.max_position for a in agents if hasattr(a, "risk")},
    }
    return metrics, extra


def run_jobs(jobs: list[Job], workers: int | None = None) -> list[tuple[list[RunMetrics], dict]]:
    workers = workers if workers is not None else min(8, os.cpu_count() or 1)
    if workers <= 1 or len(jobs) <= 1:
        return [run_job(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_job, jobs, chunksize=max(1, len(jobs) // (workers * 4))))


def solo_jobs(scenarios, seeds, kinds=AGENT_KINDS, config=None, steps=None, check=False) -> list[Job]:
    """Each agent alone in its own copy of the world (same seed => same exogenous randomness)."""
    jobs = []
    for sc in scenarios:
        s2 = sc.with_steps(steps) if steps else sc
        for seed in seeds:
            for k in kinds:
                jobs.append(Job(s2, seed, ((k, k),), config, check))
    return jobs


def tournament_jobs(scenarios, seeds, kinds=AGENT_KINDS, config=None, steps=None) -> list[Job]:
    """All agents compete in the same book at once."""
    agents = tuple((k, k) for k in kinds)
    return [Job(sc.with_steps(steps) if steps else sc, seed, agents, config) for sc in scenarios for seed in seeds]


def with_quote(config: MMConfig, **kw) -> MMConfig:
    return replace(config, quote=replace(config.quote, **kw))

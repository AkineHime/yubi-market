"""Scenario definitions: loaded from TOML files, or sampled at random for
out-of-sample generalisation tests."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from mm.exchange.matching import FeeSchedule
from mm.sim.flow import REGISTRY
from mm.sim.fundamental import FundamentalConfig

DEFAULT_DIR = Path(__file__).resolve().parents[3] / "configs" / "scenarios"


@dataclass(frozen=True)
class FlowSpec:
    type: str
    params: dict = field(default_factory=dict)
    count: int = 1


@dataclass(frozen=True)
class Scenario:
    name: str
    steps: int
    fundamental: FundamentalConfig
    fees: FeeSchedule
    flows: tuple[FlowSpec, ...]
    description: str = ""

    def with_steps(self, steps: int) -> Scenario:
        return Scenario(self.name, steps, self.fundamental, self.fees, self.flows, self.description)


def scenario_from_dict(d: dict) -> Scenario:
    fund = dict(d.get("fundamental", {}))
    if "shocks" in fund:
        fund["shocks"] = tuple((int(s), float(x)) for s, x in fund["shocks"])
    flows = []
    for f in d.get("flow", []):
        f = dict(f)
        ftype = f.pop("type")
        if ftype not in REGISTRY:
            raise ValueError(f"unknown flow type {ftype!r}")
        count = int(f.pop("count", 1))
        flows.append(FlowSpec(ftype, f, count))
    return Scenario(
        name=d["name"],
        steps=int(d.get("steps", 3000)),
        fundamental=FundamentalConfig(**fund),
        fees=FeeSchedule(**d.get("fees", {})),
        flows=tuple(flows),
        description=d.get("description", ""),
    )


def load_scenario(path: str | Path) -> Scenario:
    with open(path, "rb") as fh:
        return scenario_from_dict(tomllib.load(fh))


def load_all(directory: str | Path = DEFAULT_DIR) -> list[Scenario]:
    return [load_scenario(p) for p in sorted(Path(directory).glob("*.toml"))]


def random_scenario(seed: int, steps: int = 2000) -> Scenario:
    """A scenario the agent was never tuned on: every parameter sampled from wide ranges."""
    r = np.random.default_rng(np.random.SeedSequence([seed, 0xC0FFEE]))
    u = lambda lo, hi: float(r.uniform(lo, hi))  # noqa: E731
    shocks = ()
    if r.random() < 0.4:
        at = int(r.integers(steps // 4, 3 * steps // 4))
        size = u(40, 150) * (1 if r.random() < 0.5 else -1)
        shocks = ((at, size), (at + int(r.integers(10, 60)), -size * u(0.2, 0.8)))
    d = {
        "name": f"random-{seed}",
        "steps": steps,
        "description": "randomly sampled out-of-sample world",
        "fundamental": {
            "sigma": u(0.3, 1.5),
            "drift": u(-0.05, 0.05),
            "jump_prob": u(0.0, 0.01),
            "jump_sigma": u(5, 25),
            "regime_switch_prob": u(0.0, 0.01),
            "high_vol_mult": u(1.5, 4.0),
            "shocks": shocks,
        },
        "fees": {"taker_fee": int(r.integers(0, 31)), "maker_rebate": 0},
        "flow": [
            {"type": "background", "levels": int(r.integers(1, 6)), "size": int(r.integers(1, 8)),
             "offset": u(1.5, 4.0), "refresh_prob": u(0.1, 0.6)},
            {"type": "noise", "rate": u(0.5, 2.5), "mean_size": u(1, 4)},
            {"type": "informed", "rate": u(0.05, 0.6), "edge": u(0.5, 2.5), "max_size": int(r.integers(1, 8))},
            {"type": "sniper", "edge": u(2, 6), "max_size": int(r.integers(5, 30))},
            {"type": "momentum", "rate": u(0.0, 0.4), "threshold": u(2, 8)},
        ],
    }
    d["fees"]["maker_rebate"] = int(r.integers(0, d["fees"]["taker_fee"] + 1))
    if r.random() < 0.3:
        d["flow"].append({"type": "spoofer", "size": int(r.integers(10, 60))})
    return scenario_from_dict(d)

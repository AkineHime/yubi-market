"""Hidden 'true value' process (in ticks). Agents never observe it directly.

v_{t+1} = v_t + drift + sigma_t * Z + J_t + S_t
  sigma_t : two-state Markov regime (normal / high = sigma * high_vol_mult)
  J_t     : compound Poisson jumps, Bernoulli(jump_prob) * N(0, jump_sigma^2)
  S_t     : scheduled deterministic shocks (e.g. flash crash and rebound)
Arithmetic (not geometric) walk: over a few thousand steps around 10,000 ticks the
difference is negligible and integer-tick reasoning stays simple.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class FundamentalConfig:
    start: float = 10_000.0
    sigma: float = 0.8
    drift: float = 0.0
    jump_prob: float = 0.0
    jump_sigma: float = 0.0
    regime_switch_prob: float = 0.0
    high_vol_mult: float = 3.0
    shocks: tuple[tuple[int, float], ...] = ()
    floor: float = 100.0


class Fundamental:
    def __init__(self, cfg: FundamentalConfig, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.rng = rng
        self.value = float(cfg.start)
        self.high_vol = False
        self._shocks = dict(cfg.shocks)

    def step(self, t: int) -> float:
        c = self.cfg
        if c.regime_switch_prob > 0 and self.rng.random() < c.regime_switch_prob:
            self.high_vol = not self.high_vol
        sigma = c.sigma * (c.high_vol_mult if self.high_vol else 1.0)
        dv = c.drift + sigma * self.rng.standard_normal()
        if c.jump_prob > 0 and self.rng.random() < c.jump_prob:
            dv += c.jump_sigma * self.rng.standard_normal()
        dv += self._shocks.get(t, 0.0)
        self.value = max(c.floor, self.value + dv)
        return self.value

    def add_shock(self, t: int, dv: float) -> None:
        self._shocks[t] = self._shocks.get(t, 0.0) + dv

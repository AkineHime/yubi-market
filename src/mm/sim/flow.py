"""Scripted market participants. They submit straight to the exchange and some of
them (informed traders, snipers) see the hidden true value -- that is what makes
their flow toxic to a market maker.

Every participant draws randomness only from its own generator, so adding or
removing one participant never changes the random stream of another.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from mm.core.types import Side
from mm.exchange.matching import Exchange


@dataclass(slots=True)
class WorldState:
    """Read-only context the engine passes to every participant."""

    t: int
    value: float
    mids: deque[float] = field(default_factory=lambda: deque(maxlen=256))


class Participant:
    name: str = "participant"
    fast: bool = False  # fast participants act before everyone else each step

    def __init__(self, name: str, rng: np.random.Generator) -> None:
        self.name = name
        self.rng = rng

    def act(self, ex: Exchange, world: WorldState) -> None:  # pragma: no cover - interface
        raise NotImplementedError


class BackgroundLiquidity(Participant):
    """Other passive liquidity: a ladder of quotes around a *lagged, noisy* value
    estimate. Gives the book realistic depth and a natural market spread."""

    def __init__(self, name, rng, levels=5, size=5, offset=2.0, refresh_prob=0.3,
                 lag_alpha=0.2, noise=0.5):
        super().__init__(name, rng)
        self.levels, self.size, self.offset = int(levels), int(size), float(offset)
        self.refresh_prob, self.lag_alpha, self.noise = refresh_prob, lag_alpha, noise
        self.est: float | None = None

    def act(self, ex, world):
        obs = world.value + self.noise * self.rng.standard_normal()
        self.est = obs if self.est is None else self.est + self.lag_alpha * (obs - self.est)
        if self.rng.random() >= self.refresh_prob and ex.book.open_orders(self.name):
            return
        ex.cancel_all(self.name)
        top_bid = math.floor(self.est - self.offset)
        top_ask = math.ceil(self.est + self.offset)
        for i in range(self.levels):
            if top_bid - i > 0:
                ex.submit_limit(self.name, Side.BUY, top_bid - i, self.size, post_only=True)
            ex.submit_limit(self.name, Side.SELL, top_ask + i, self.size, post_only=True)


class NoiseTrader(Participant):
    """Uninformed liquidity takers: Poisson arrivals, random side, geometric size.
    This is the flow a market maker earns its spread from."""

    def __init__(self, name, rng, rate=1.0, mean_size=2.0, max_slippage=6):
        super().__init__(name, rng)
        self.rate, self.p, self.max_slippage = rate, 1.0 / max(mean_size, 1.0), int(max_slippage)

    def act(self, ex, world):
        for _ in range(self.rng.poisson(self.rate)):
            side = Side.BUY if self.rng.random() < 0.5 else Side.SELL
            qty = int(self.rng.geometric(self.p))
            ref = ex.book.best(side.opposite)
            if ref is None:
                continue
            limit = ref + self.max_slippage if side is Side.BUY else ref - self.max_slippage
            ex.submit_ioc(self.name, side, qty, max(1, limit))


class InformedTrader(Participant):
    """Sees the true value with a little noise and trades whenever quotes are
    mispriced by more than ``edge`` ticks -- classic adverse selection."""

    def __init__(self, name, rng, rate=0.3, edge=1.0, max_size=5, signal_noise=0.3):
        super().__init__(name, rng)
        self.rate, self.edge, self.max_size, self.signal_noise = rate, edge, int(max_size), signal_noise

    def act(self, ex, world):
        if self.rng.random() >= self.rate:
            return
        signal = world.value + self.signal_noise * self.rng.standard_normal()
        ba, bb = ex.book.best_ask, ex.book.best_bid
        qty = int(self.rng.integers(1, self.max_size + 1))
        if ba is not None and ba <= signal - self.edge:
            ex.submit_ioc(self.name, Side.BUY, qty, math.floor(signal - self.edge))
        elif bb is not None and bb >= signal + self.edge:
            ex.submit_ioc(self.name, Side.SELL, qty, math.ceil(signal + self.edge))


class Sniper(Participant):
    """Latency arbitrageur: acts first every step and sweeps any quote left stale
    after the true value moved (jumps, crashes)."""

    fast = True

    def __init__(self, name, rng, edge=3.0, max_size=20):
        super().__init__(name, rng)
        self.edge, self.max_size = edge, int(max_size)

    def act(self, ex, world):
        v = world.value
        ba, bb = ex.book.best_ask, ex.book.best_bid
        if ba is not None and ba <= v - self.edge:
            ex.submit_ioc(self.name, Side.BUY, self.max_size, math.floor(v - self.edge))
        if bb is not None and bb >= v + self.edge:
            ex.submit_ioc(self.name, Side.SELL, self.max_size, math.ceil(v + self.edge))


class MomentumTrader(Participant):
    """Chases recent mid-price moves; amplifies trends and crashes."""

    def __init__(self, name, rng, lookback=20, threshold=4.0, rate=0.3, size=3, max_slippage=4):
        super().__init__(name, rng)
        self.lookback, self.threshold, self.rate = int(lookback), threshold, rate
        self.size, self.max_slippage = int(size), int(max_slippage)

    def act(self, ex, world):
        mids = world.mids
        if len(mids) <= self.lookback or self.rng.random() >= self.rate:
            return
        move = mids[-1] - mids[-1 - self.lookback]
        if abs(move) < self.threshold:
            return
        side = Side.BUY if move > 0 else Side.SELL
        ref = ex.book.best(side.opposite)
        if ref is None:
            return
        limit = ref + self.max_slippage if side is Side.BUY else ref - self.max_slippage
        ex.submit_ioc(self.name, side, self.size, max(1, limit))


class Spoofer(Participant):
    """Layers a large fake order at the touch on one side (to fake pressure and drag
    the microprice), then sells/buys into the reaction and pulls the fake order."""

    def __init__(self, name, rng, size=40, trade_size=4, period=6):
        super().__init__(name, rng)
        self.size, self.trade_size, self.period = int(size), int(trade_size), int(period)
        self.side: Side | None = None

    def act(self, ex, world):
        phase = world.t % self.period
        if phase == 0:
            ex.cancel_all(self.name)
            self.side = Side.BUY if self.rng.random() < 0.5 else Side.SELL
            touch = ex.book.best(self.side)
            if touch is not None:
                ex.submit_limit(self.name, self.side, touch, self.size, post_only=True)
        elif phase == 1 and self.side is not None:
            ex.cancel_all(self.name)
            real = self.side.opposite  # fake bid -> real sell, and vice versa
            ex.submit_ioc(self.name, real, self.trade_size)


REGISTRY: dict[str, type[Participant]] = {
    "background": BackgroundLiquidity,
    "noise": NoiseTrader,
    "informed": InformedTrader,
    "sniper": Sniper,
    "momentum": MomentumTrader,
    "spoofer": Spoofer,
}

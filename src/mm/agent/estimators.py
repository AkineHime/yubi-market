"""Online estimators. Each is O(1) per update and allocation-free in steady state,
so the agent's decision latency does not grow with history length."""

from __future__ import annotations

import math
from collections import deque

from mm.core.types import Side


def halflife_to_lambda(halflife: float) -> float:
    """EWMA decay so an observation's weight halves after ``halflife`` updates."""
    return 0.5 ** (1.0 / max(halflife, 1e-9))


class EwmaVol:
    """Per-step volatility of the mid price, in ticks.

    var_t = lam * var_{t-1} + (1 - lam) * dm^2 / gap
    (``gap`` = steps since the previous observation, so missing mids don't inflate vol)."""

    def __init__(self, halflife: float = 50.0, sigma0: float = 1.0, floor: float = 0.05):
        self.lam = halflife_to_lambda(halflife)
        self.var = sigma0**2
        self.floor = floor
        self._last: tuple[int, float] | None = None
        self.last_move = 0.0

    def update(self, t: int, mid: float) -> None:
        if self._last is not None:
            t0, m0 = self._last
            gap = max(1, t - t0)
            dm = mid - m0
            self.last_move = dm
            self.var = self.lam * self.var + (1 - self.lam) * (dm * dm) / gap
        self._last = (t, mid)

    @property
    def sigma(self) -> float:
        return max(self.floor, math.sqrt(self.var))


class FlowImbalance:
    """Exponentially decayed signed aggressor volume, in [-1, 1].
    +1 = all recent volume was aggressive buying (price likely to rise)."""

    def __init__(self, halflife: float = 10.0):
        self.lam = halflife_to_lambda(halflife)
        self.buy = 0.0
        self.sell = 0.0

    def decay(self) -> None:
        self.buy *= self.lam
        self.sell *= self.lam

    def add(self, aggressor: Side, qty: int) -> None:
        if aggressor is Side.BUY:
            self.buy += qty
        else:
            self.sell += qty

    @property
    def value(self) -> float:
        tot = self.buy + self.sell
        return 0.0 if tot < 1e-9 else (self.buy - self.sell) / tot


class Vpin:
    """Volume-synchronised probability of informed trading (Easley, Lopez de Prado, O'Hara).

    Trades fill equal-volume buckets of size B; each bucket scores |V_buy - V_sell| / B;
    VPIN is the mean score over the last ``window`` buckets. Uninformed flow gives low
    VPIN; one-sided informed flow pushes it toward 1."""

    def __init__(self, bucket: int = 20, window: int = 10):
        self.bucket = bucket
        self.scores: deque[float] = deque(maxlen=window)
        self._b = 0
        self._s = 0

    def add(self, aggressor: Side, qty: int) -> None:
        while qty > 0:
            room = self.bucket - self._b - self._s
            take = min(room, qty)
            if aggressor is Side.BUY:
                self._b += take
            else:
                self._s += take
            qty -= take
            if self._b + self._s >= self.bucket:
                self.scores.append(abs(self._b - self._s) / self.bucket)
                self._b = self._s = 0

    @property
    def value(self) -> float:
        return sum(self.scores) / len(self.scores) if self.scores else 0.0


class MarkoutTracker:
    """Measures adverse selection on our *own* fills.

    markout_h = side * (mid_{t+h} - fill_price)   (ticks per lot; positive = good fill)
    An EWMA of markouts that turns negative means the people trading with us know
    where the price is going. ``adverse`` returns that loss in ticks per lot (>= 0)."""

    def __init__(self, horizon: int = 10, halflife: float = 30.0):
        self.horizon = horizon
        self.lam = halflife_to_lambda(halflife)
        self.ewma = 0.0
        self.count = 0
        self._pending: deque[tuple[int, int, int, int]] = deque()

    def on_fill(self, t: int, side: Side, price: int, qty: int) -> None:
        self._pending.append((t, int(side), price, qty))

    def update(self, t: int, mid: float | None) -> None:
        if mid is None:
            return
        while self._pending and self._pending[0][0] + self.horizon <= t:
            _, s, p, q = self._pending.popleft()
            m = s * (mid - p)
            w = 1 - self.lam ** q  # a fill of q lots counts as q observations
            self.ewma = (1 - w) * self.ewma + w * m
            self.count += 1

    @property
    def adverse(self) -> float:
        return max(0.0, -self.ewma)


class JumpDetector:
    """Flags a regime break when one mid move exceeds k sigma; stays hot for ``cooldown`` steps."""

    def __init__(self, k: float = 4.0, min_ticks: float = 3.0, cooldown: int = 20):
        self.k, self.min_ticks, self.cooldown = k, min_ticks, cooldown
        self.remaining = 0

    def update(self, move: float, sigma: float) -> None:
        if abs(move) >= max(self.k * sigma, self.min_ticks):
            self.remaining = self.cooldown
        elif self.remaining > 0:
            self.remaining -= 1

    @property
    def active(self) -> bool:
        return self.remaining > 0

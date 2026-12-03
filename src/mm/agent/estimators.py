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
        self.last_gap = 1  # steps the last move was spread over

    def update(self, t: int, mid: float) -> None:
        if self._last is not None:
            t0, m0 = self._last
            gap = max(1, t - t0)
            dm = mid - m0
            self.last_move = dm
            self.last_gap = gap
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


class FillRateModel:
    """Learns how fast a quote gets filled as a function of its distance from fair value,
    fitting the standard intensity  lambda(delta) = A * exp(-k * delta).

    It learns from the public tape, not from our own fills, so every distance is
    observed every step (our own quotes would only ever probe two or three distances).
    By price priority, a buy trade printing at fair + d or higher would have filled a
    sell quote of ours resting at fair + d; so per step and per side, the furthest
    distance aggressive traders reached tells us, for every d, whether a quote at d
    would have been hit. Exponentially decayed hit rates per whole-tick distance give a
    probability p, converted to an intensity with lambda = -ln(1 - p); a weighted
    least-squares line through (d, ln lambda) gives -k (slope) and ln A (intercept).
    Bounded, refitted every ``refit_every`` steps, O(max_dist) per step."""

    def __init__(self, halflife: float = 1500.0, max_dist: int = 15, k0: float = 1.0, a0: float = 0.3,
                 min_hits: float = 3.0, k_bounds=(0.2, 5.0), a_bounds=(0.01, 5.0), refit_every: int = 25):
        self.lam = halflife_to_lambda(halflife)
        self.max_dist = max_dist
        self.exposure = 0.0
        self.hits = [0.0] * (max_dist + 1)
        self._w = 1.0
        self.k, self.A = k0, a0
        self.min_hits, self.k_bounds, self.a_bounds = min_hits, k_bounds, a_bounds
        self.refit_every, self._n, self.fitted = refit_every, 0, False

    def observe(self, reaches: list[float]) -> None:
        """``reaches``: per side, the furthest distance from fair that aggressive traders
        traded at this step (``-inf`` if that side saw no aggressive trade)."""
        # Lazy decay: rather than shrinking every bucket each step, new observations get a
        # weight that grows by 1/lam per step; ratios (all the fit uses) are unchanged.
        self._w /= self.lam
        w = self._w
        self.exposure += len(reaches) * w
        top = self.max_dist
        for r in reaches:
            if r >= 0:
                for d in range(min(top, int(r)) + 1):
                    self.hits[d] += w
        if w > 1e150:  # rescale long before float overflow
            self.exposure /= w
            self.hits = [h / w for h in self.hits]
            self._w = 1.0
        self._n += 1
        if self._n % self.refit_every == 0:
            self.fit()

    def fit(self) -> None:
        pts = []
        for d in range(1, self.max_dist + 1):  # d = 0 is the touch itself, not a quote we post
            h = self.hits[d] / self._w  # decayed hit count
            if h >= self.min_hits and self.exposure > 0:
                p = min(self.hits[d] / self.exposure, 0.99)
                pts.append((float(d), math.log(-math.log1p(-p)), h))
        if len(pts) < 3:
            return
        w = sum(e for _, _, e in pts)
        mx = sum(d * e for d, _, e in pts) / w
        my = sum(y * e for _, y, e in pts) / w
        sxx = sum(e * (d - mx) ** 2 for d, _, e in pts)
        if sxx <= 0:
            return
        slope = sum(e * (d - mx) * (y - my) for d, y, e in pts) / sxx
        self.k = min(self.k_bounds[1], max(self.k_bounds[0], -slope))
        self.A = min(self.a_bounds[1], max(self.a_bounds[0], math.exp(my - slope * mx)))
        self.fitted = True

"""The adaptive market maker: estimators -> fair value -> A-S quotes -> risk gate.

Per event (one MarketView):
  1. strip our own orders out of the visible book (so we never chase our own quotes)
  2. update estimators: volatility, jump detector, flow imbalance, VPIN, own-fill markouts
  3. fair value = microprice of the external book (fallback: last trade / last fair)
  4. toxicity = blend of excess VPIN and realised adverse markouts, in [0, 1]
  5. quotes from Avellaneda-Stoikov + toxicity extensions (mm.agent.quoting)
  6. diff desired quotes against resting orders (keep queue priority when unchanged)
  7. everything passes through the RiskManager gate; kill switch => cancel + flatten
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from mm.agent.estimators import EwmaVol, FillRateModel, FlowImbalance, JumpDetector, MarkoutTracker, Vpin
from mm.agent.interface import MarketView, OpenOrder
from mm.agent.quoting import QuoteParams, compute_quotes
from mm.agent.risk import RiskLimits, RiskManager
from mm.core.types import Action, Cancel, CancelAll, Place, Side, Take


@dataclass(frozen=True, slots=True)
class ToxicityParams:
    vpin_base: float = 0.45  # VPIN level produced by purely random flow at our bucket size
    vpin_weight: float = 0.5
    markout_scale: float = 1.0  # ticks/lot of adverse markout that maps to toxicity 0.5
    markout_weight: float = 0.7


@dataclass(frozen=True, slots=True)
class MMConfig:
    quote: QuoteParams = field(default_factory=QuoteParams)
    risk: RiskLimits = field(default_factory=RiskLimits)
    tox: ToxicityParams = field(default_factory=ToxicityParams)
    use_toxicity: bool = True  # False => plain A-S (baseline)
    vol_halflife: float = 50.0
    sigma0: float = 1.0
    flatten_rate: int = 5  # lots per step when killed
    stale_widen: float = 0.6  # extra half-spread multiplier per step without an external mid
    keep_fraction: float = 0.5  # keep a resting order if price matches and >= this share remains
    micro_size_cap: float = 10.0  # anti-spoofing: clip touch sizes when computing microprice
    jump_gap_norm: bool = False  # judge a move made over g silent steps against sigma*sqrt(g)
    one_sided_fair: bool = True  # with one external side, keep fair consistent with it
    learn_fill_rate: bool = True  # fit A and k of the fill intensity online (FillRateModel)


def external_levels(levels, own: dict[int, int]) -> list[tuple[int, int]]:
    """Book levels with our own resting quantity removed."""
    out = []
    for p, q in levels:
        q2 = q - own.get(p, 0)
        if q2 > 0:
            out.append((p, q2))
    return out


def microprice(bids, asks, size_cap: float | None = None) -> float | None:
    """Size-weighted mid of the touch. ``size_cap`` clips each side's size first, so a
    single huge (possibly fake) order cannot drag fair value to its own side."""
    if not bids or not asks:
        return None
    (pb, qb), (pa, qa) = bids[0], asks[0]
    if size_cap is not None:
        qb, qa = min(qb, size_cap), min(qa, size_cap)
    return (pb * qa + pa * qb) / (qa + qb)


class AdaptiveMarketMaker:
    def __init__(self, name: str = "adaptive", config: MMConfig | None = None) -> None:
        self.name = name
        self.cfg = config or MMConfig()
        c = self.cfg
        self.vol = EwmaVol(c.vol_halflife, c.sigma0)
        self.jump = JumpDetector()
        self.imb = FlowImbalance()
        self.vpin = Vpin()
        self.markout = MarkoutTracker()
        self.risk = RiskManager(c.risk)
        self.fair: float | None = None
        self.last_trade: float | None = None
        self.stale = 0
        self.ext_half: float | None = None  # EWMA of the external half-spread
        self.fills = FillRateModel(k0=c.quote.k, a0=c.quote.arrival_a)
        self.last_decision = None

    # ------------------------------------------------------------- signals
    def toxicity(self) -> float:
        t = self.cfg.tox
        v = max(0.0, self.vpin.value - t.vpin_base) / (1.0 - t.vpin_base)
        a = self.markout.adverse
        m = a / (a + t.markout_scale) if a > 0 else 0.0
        return min(1.0, t.vpin_weight * v + t.markout_weight * m)

    def _update(self, view: MarketView) -> float | None:
        own_b: dict[int, int] = {}
        own_a: dict[int, int] = {}
        for o in view.open_orders:
            d = own_b if o.side is Side.BUY else own_a
            d[o.price] = d.get(o.price, 0) + o.remaining
        bids = external_levels(view.bids, own_b)
        asks = external_levels(view.asks, own_a)

        self.imb.decay()
        for tr in view.trades:
            self.imb.add(tr.aggressor, tr.qty)
            self.vpin.add(tr.aggressor, tr.qty)
            self.last_trade = float(tr.price)
        for f in view.my_fills:
            side = f.side_for(self.name)
            if side is not None:
                self.markout.on_fill(f.ts, side, f.price, f.qty)
        if self.cfg.learn_fill_rate and self.fair is not None:
            # how far from (last step's) fair aggressive buyers and sellers reached
            up = dn = -math.inf
            for tr in view.trades:
                if tr.aggressor is Side.BUY:
                    up = max(up, tr.price - self.fair)
                elif tr.aggressor is Side.SELL:
                    dn = max(dn, self.fair - tr.price)
            self.fills.observe([up, dn])

        c = self.cfg
        cap = c.micro_size_cap if c.use_toxicity else None
        mp = microprice(bids, asks, cap)
        if mp is not None:
            sigma_before = self.vol.sigma
            self.vol.update(view.t, (bids[0][0] + asks[0][0]) / 2.0)
            move = self.vol.last_move
            if c.jump_gap_norm:
                move /= math.sqrt(self.vol.last_gap)
            self.jump.update(move, sigma_before)
            self.ext_half = (asks[0][0] - bids[0][0]) / 2.0 if self.ext_half is None else (
                0.9 * self.ext_half + 0.1 * (asks[0][0] - bids[0][0]) / 2.0)
            self.fair = mp
            self.stale = 0
        else:
            self.stale += 1
            if self.last_trade is not None and (self.fair is None or self.stale > 5):
                self.fair = self.last_trade
            if c.one_sided_fair and self.fair is not None and (bids or asks):
                # one side visible: fair can't sit beyond it (a typical half-spread inside it)
                h = self.ext_half if self.ext_half is not None else c.quote.min_half_spread
                if asks and not bids:
                    self.fair = min(self.fair, asks[0][0] - h)
                elif bids and not asks:
                    self.fair = max(self.fair, bids[0][0] + h)
        self.markout.update(view.t, self.fair)
        return self.fair

    # ------------------------------------------------------------ decisions
    def on_event(self, view: MarketView) -> list[Action]:
        if view.sanity_issues():
            return self.risk.filter([CancelAll()], view, None)
        fair = self._update(view)
        if fair is None:
            return self.risk.filter([CancelAll()], view, None)

        self.risk.update_kill(view, fair)
        if self.risk.killed:
            return self.risk.filter(self._flatten(view, fair), view, fair)

        c = self.cfg
        d = compute_quotes(
            fair=fair,
            sigma=self.vol.sigma,
            q=view.position,
            inv_limit=c.risk.max_position,
            toxicity=self.toxicity(),
            imbalance=self.imb.value,
            jump_active=self.jump.active,
            p=c.quote,
            use_toxicity=c.use_toxicity,
            k=self.fills.k if c.learn_fill_rate else None,
            arrival_a=self.fills.A if c.learn_fill_rate else None,
        )
        if self.stale and c.use_toxicity:  # no external two-sided book: widen
            widen = math.ceil(d.half_spread * c.stale_widen * min(self.stale, 20))
            d = type(d)(
                d.bid_px - widen if d.bid_px is not None else None, d.bid_qty,
                d.ask_px + widen if d.ask_px is not None else None, d.ask_qty,
                d.reservation, d.half_spread + widen,
            )
        self.last_decision = d
        desired = []
        if d.bid_px is not None:
            desired.append((Side.BUY, d.bid_px, d.bid_qty))
        if d.ask_px is not None:
            desired.append((Side.SELL, d.ask_px, d.ask_qty))
        return self.risk.filter(reconcile(view.open_orders, desired, c.keep_fraction), view, fair)

    def state(self) -> dict:
        """What the agent currently believes and intends, for the live demo and report.
        Read-only: calling it never changes a decision."""
        d = self.last_decision
        return {
            "fair": self.fair, "sigma": self.vol.sigma, "last_move": self.vol.last_move,
            "toxicity": self.toxicity(), "vpin": self.vpin.value, "adverse": self.markout.adverse,
            "imbalance": self.imb.value, "jump": self.jump.active, "stale": self.stale,
            "killed": self.risk.killed, "kill_reason": self.risk.kill_reason,
            "reservation": d.reservation if d else None, "half_spread": d.half_spread if d else None,
            "bid": d.bid_px if d else None, "bid_qty": d.bid_qty if d else 0,
            "ask": d.ask_px if d else None, "ask_qty": d.ask_qty if d else 0,
            "limit": self.cfg.risk.max_position,
        }

    def _flatten(self, view: MarketView, fair: float) -> list[Action]:
        acts: list[Action] = [CancelAll()]
        q = view.position
        if q != 0:
            n = min(abs(q), self.cfg.flatten_rate)
            slip = max(2, math.ceil(2 * self.vol.sigma))
            if q > 0:
                acts.append(Take(Side.SELL, n, max(1, math.floor(fair - slip))))
            else:
                acts.append(Take(Side.BUY, n, math.ceil(fair + slip)))
        return acts


def reconcile(
    open_orders: tuple[OpenOrder, ...], desired: list[tuple[Side, int, int]], keep_fraction: float
) -> list[Action]:
    """Minimal cancel/place diff. An existing order is kept (preserving queue priority)
    if it is at the desired price and still holds at least ``keep_fraction`` of the size."""
    want = {side: (px, qty) for side, px, qty in desired}
    actions: list[Action] = []
    satisfied: set[Side] = set()
    for o in open_orders:
        target = want.get(o.side)
        keep = (
            target is not None
            and o.side not in satisfied
            and o.price == target[0]
            and target[1] * keep_fraction <= o.remaining <= target[1]
        )
        if keep:
            satisfied.add(o.side)
        else:
            actions.append(Cancel(o.oid))
    for side, (px, qty) in want.items():
        if side not in satisfied and qty > 0:
            actions.append(Place(side, px, qty, post_only=True))
    return actions

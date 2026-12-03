"""Baselines the adaptive agent is benchmarked against. Both use the same risk gate,
so any difference in results comes from the quoting strategy alone."""

from __future__ import annotations

from mm.agent.interface import MarketView
from mm.agent.market_maker import AdaptiveMarketMaker, MMConfig, external_levels, reconcile
from mm.agent.risk import RiskLimits, RiskManager
from mm.core.types import Action, CancelAll, Side


class FixedSpreadMM:
    """Symmetric quotes at external mid +/- half_spread, fixed size, no inventory skew."""

    def __init__(self, name: str = "fixed", half_spread: int = 2, size: int = 5,
                 limits: RiskLimits | None = None) -> None:
        self.name = name
        self.half_spread = half_spread
        self.size = size
        self.risk = RiskManager(limits)
        self.mid: float | None = None

    def on_event(self, view: MarketView) -> list[Action]:
        if view.sanity_issues():
            return self.risk.filter([CancelAll()], view, None)
        own_b, own_a = {}, {}
        for o in view.open_orders:
            d = own_b if o.side is Side.BUY else own_a
            d[o.price] = d.get(o.price, 0) + o.remaining
        bids, asks = external_levels(view.bids, own_b), external_levels(view.asks, own_a)
        if bids and asks:
            self.mid = (bids[0][0] + asks[0][0]) / 2.0
        if self.mid is None:
            return []
        self.risk.update_kill(view, self.mid)
        if self.risk.killed:
            return self.risk.filter([CancelAll()], view, self.mid)
        m = round(self.mid)
        desired = [(Side.BUY, m - self.half_spread, self.size), (Side.SELL, m + self.half_spread, self.size)]
        return self.risk.filter(reconcile(view.open_orders, desired, 0.5), view, self.mid)


def naive_as(name: str = "naive_as") -> AdaptiveMarketMaker:
    """Plain Avellaneda-Stoikov: same machinery, toxicity/jump/imbalance layers switched off,
    textbook fixed k, and none of the later thin-market refinements."""
    return AdaptiveMarketMaker(name, MMConfig(use_toxicity=False, learn_fill_rate=False,
                                              one_sided_fair=False, stale_widen=0.1))

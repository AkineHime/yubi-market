"""Adversarial scenarios: hostile flow, crashes, spoofing, broken feeds.

Performance claims use HOLDOUT seeds only (never seen by calibration), and the
comparisons are paired: every agent faces the same seeded world."""

import math
import statistics as st

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st_

from mm.agent.interface import MarketView, OpenOrder
from mm.agent.market_maker import AdaptiveMarketMaker, MMConfig
from mm.agent.risk import RiskLimits
from mm.bench import HOLDOUT_SEEDS, make_agent
from mm.core.types import CancelAll, Place, Side
from mm.metrics.stats import max_drawdown, run_metrics
from mm.sim.engine import Simulation
from mm.sim.flow import Participant
from mm.sim.scenario import load_all, random_scenario

SC = {s.name: s for s in load_all()}
SEEDS = HOLDOUT_SEEDS[:4]


def solo(kind, sc, seed, steps=2000):
    a = make_agent(kind)
    return run_metrics(Simulation(sc.with_steps(steps), [a], seed).run(), a.name)


def mean(kind, sc, metric, seeds=SEEDS, steps=2000):
    return st.mean(getattr(solo(kind, sc, s, steps), metric) for s in seeds)


def test_toxic_flow_better_risk_adjusted_than_fixed_spread():
    assert mean("adaptive", SC["toxic"], "sharpe") > 1.5 * mean("fixed", SC["toxic"], "sharpe")


def test_flash_crash_limits_drawdown():
    ours = mean("adaptive", SC["flash_crash"], "max_drawdown", steps=3000)
    fixed = mean("fixed", SC["flash_crash"], "max_drawdown", steps=3000)
    assert ours < 0.75 * fixed


def test_spoofing_resistance_beats_plain_as():
    # the size-capped microprice is the only difference that matters here
    assert mean("adaptive", SC["spoofing"], "sharpe") > mean("naive_as", SC["spoofing"], "sharpe")


def test_generalises_to_unseen_worlds():
    worlds = [random_scenario(500 + i, steps=1500) for i in range(8)]
    ours = [solo("adaptive", w, 1).sharpe for w in worlds]
    plain = [solo("naive_as", w, 1).sharpe for w in worlds]
    fixed = [solo("fixed", w, 1).sharpe for w in worlds]
    assert st.mean(ours) > st.mean(plain) and st.mean(ours) > st.mean(fixed)


class OneSidedSweeper(Participant):
    """Hostile: dumps on the best bid every step, whatever the price."""

    def act(self, ex, world):
        ex.submit_ioc(self.name, Side.SELL, 25)


def test_one_sided_sweep_never_breaks_inventory_limit():
    a = AdaptiveMarketMaker()
    sim = Simulation(SC["calm"].with_steps(600), [a], seed=1, check_invariants=True)
    sim.slow.append(OneSidedSweeper("sweeper", np.random.default_rng(0)))
    res = sim.run()
    inv = res.records[a.name].inventory
    assert max(abs(x) for x in inv) <= a.risk.limits.max_position
    assert max(inv) > 0  # it really was pushed long


class KillAuditor(AdaptiveMarketMaker):
    """Records every action emitted after the kill switch tripped."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.after_kill = []

    def on_event(self, view):
        was = self.risk.killed
        acts = super().on_event(view)
        if was:
            self.after_kill.append((view.position, acts))
        return acts


def test_kill_switch_trips_and_only_flattens():
    crash = SC["flash_crash"]
    a = KillAuditor("auditor", MMConfig(risk=RiskLimits(max_drawdown=300.0)))
    res = Simulation(crash, [a], seed=HOLDOUT_SEEDS[0], check_invariants=True).run()
    assert a.risk.killed and "drawdown" in a.risk.kill_reason
    assert a.after_kill
    for pos, acts in a.after_kill:
        assert not any(isinstance(x, Place) for x in acts)
        for x in acts:
            if hasattr(x, "side"):
                assert (pos > 0 and x.side is Side.SELL) or (pos < 0 and x.side is Side.BUY)
    inv = res.records[a.name].inventory
    assert abs(inv[-1]) <= abs(max(inv, key=abs))


@settings(max_examples=300, deadline=None)
@given(
    st_.lists(st_.tuples(st_.one_of(st_.integers(-5, 20_000), st_.floats(allow_nan=True, allow_infinity=True)),
                         st_.one_of(st_.integers(-5, 50), st_.floats(allow_nan=True))), max_size=4),
    st_.lists(st_.tuples(st_.one_of(st_.integers(-5, 20_000), st_.floats(allow_nan=True)),
                         st_.integers(-5, 50)), max_size=4),
    st_.one_of(st_.integers(-100, 100), st_.floats(allow_nan=True, allow_infinity=True)),
)
def test_garbage_feed_never_crashes_and_never_quotes_into_it(bids, asks, position):
    a = AdaptiveMarketMaker()
    v = MarketView(t=5, bids=tuple(bids), asks=tuple(asks), trades=(), my_fills=(), position=position,
                   cash=0, open_orders=(OpenOrder(1, Side.BUY, 9_000, 1),))
    acts = a.on_event(v)
    if v.sanity_issues():
        assert acts == [CancelAll()]
    for x in acts:
        if isinstance(x, Place):
            assert isinstance(x.price, int) and x.qty > 0 and math.isfinite(x.price)


def test_drawdown_helper():
    assert max_drawdown([1, 3, 2, 5, 1]) == 4

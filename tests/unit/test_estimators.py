import math

import numpy as np
import pytest

from mm.agent.estimators import EwmaVol, FlowImbalance, JumpDetector, MarkoutTracker, Vpin, halflife_to_lambda
from mm.core.types import Side


def test_halflife():
    assert halflife_to_lambda(10) ** 10 == pytest.approx(0.5)


def test_ewma_vol_recovers_known_sigma():
    rng = np.random.default_rng(0)
    v = EwmaVol(halflife=200, sigma0=5.0)
    m = 1000.0
    for t in range(5000):
        m += 1.3 * rng.standard_normal()
        v.update(t, m)
    assert v.sigma == pytest.approx(1.3, rel=0.15)


def test_ewma_vol_normalises_gaps():
    a, b = EwmaVol(halflife=1, sigma0=1), EwmaVol(halflife=1, sigma0=1)
    a.update(0, 100.0); a.update(4, 104.0)  # 4 ticks over 4 steps -> var 4 per step
    b.update(0, 100.0); b.update(1, 104.0)  # 4 ticks in one step  -> var 16
    assert a.var < b.var


def test_flow_imbalance_sign_and_bounds():
    f = FlowImbalance()
    f.add(Side.BUY, 10)
    f.add(Side.SELL, 2)
    assert 0 < f.value <= 1
    for _ in range(200):
        f.decay()
    f.add(Side.SELL, 5)
    assert f.value < -0.9


def test_vpin_one_sided_vs_balanced():
    one, bal = Vpin(bucket=10, window=5), Vpin(bucket=10, window=5)
    for _ in range(50):
        one.add(Side.BUY, 1)
        bal.add(Side.BUY if _ % 2 else Side.SELL, 1)
    assert one.value == pytest.approx(1.0)
    assert bal.value == pytest.approx(0.0)


def test_vpin_splits_large_trades_across_buckets():
    v = Vpin(bucket=10, window=10)
    v.add(Side.BUY, 35)
    assert len(v.scores) == 3


def test_markout_detects_adverse_selection():
    m = MarkoutTracker(horizon=2, halflife=1)
    m.on_fill(0, Side.BUY, 100, 1)  # we bought at 100
    m.update(1, 97.0)  # not resolved yet
    assert m.count == 0
    m.update(2, 97.0)  # price fell 3 -> adverse 3
    # halflife 1 => a 1-lot fill gets weight 0.5: ewma = 0.5 * (-3) = -1.5
    assert m.adverse == pytest.approx(1.5)
    good = MarkoutTracker(horizon=1)
    good.on_fill(0, Side.SELL, 100, 1)
    good.update(1, 98.0)
    assert good.adverse == 0.0


def test_jump_detector_cooldown():
    j = JumpDetector(k=4, min_ticks=3, cooldown=3)
    j.update(1.0, 1.0)
    assert not j.active
    j.update(10.0, 1.0)
    assert j.active
    for _ in range(3):
        j.update(0.0, 1.0)
    assert not j.active
    assert math.isfinite(j.remaining)

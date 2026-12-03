"""Whole-system invariants: full simulations with every per-step check switched on."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mm.bench import AGENT_KINDS, make_agent
from mm.sim.engine import Simulation
from mm.sim.scenario import load_all, random_scenario

SCENARIOS = load_all()


def run_all(sc, seed, steps=800):
    agents = [make_agent(k) for k in AGENT_KINDS]
    res = Simulation(sc.with_steps(steps), agents, seed, check_invariants=True).run()
    for a in agents:
        lim = a.risk.limits.max_position
        assert max(abs(x) for x in res.records[a.name].inventory) <= lim, a.name
    return res


@pytest.mark.parametrize("sc", SCENARIOS, ids=lambda s: s.name)
def test_named_scenarios_hold_invariants(sc):
    res = run_all(sc, seed=7)
    assert res.invariant_checks == res.steps


@settings(max_examples=12, deadline=None)
@given(st.integers(0, 10**6))
def test_unseen_random_worlds_hold_invariants(seed):
    run_all(random_scenario(seed, steps=600), seed)


def test_determinism_same_seed_same_fills():
    sc = SCENARIOS[0]
    assert run_all(sc, 3).fill_hash == run_all(sc, 3).fill_hash


def test_different_seed_different_world():
    sc = SCENARIOS[0]
    assert run_all(sc, 3).fill_hash != run_all(sc, 4).fill_hash


def test_scenarios_parse():
    names = {s.name for s in SCENARIOS}
    assert {"calm", "toxic", "flash_crash", "spoofing", "thin_book"} <= names

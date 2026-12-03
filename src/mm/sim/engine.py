"""Deterministic discrete-step simulation.

Each step t:
  1. hidden true value moves
  2. fast participants (snipers) act      -> they hit quotes left stale by step 1
  3. other participants act, in a seeded random order
  4. market-making agents receive a MarketView and act, in a seeded random order
  5. every agent is marked to the true value; optional invariant checks run

Given (scenario, agents, seed) the full fill log is byte-identical across runs.
"""

from __future__ import annotations

import hashlib
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from mm.agent.interface import Agent, MarketView, OpenOrder
from mm.core.types import CASH_SCALE, Cancel, CancelAll, Fill, Place, Side, Take, Trade
from mm.exchange.matching import Exchange
from mm.sim.flow import REGISTRY, Participant, WorldState
from mm.sim.fundamental import Fundamental
from mm.sim.scenario import Scenario


@dataclass
class AgentRecord:
    name: str
    pnl: list[float] = field(default_factory=list)  # mark-to-true-value, ticks*lots
    inventory: list[int] = field(default_factory=list)
    latency_ns: list[int] = field(default_factory=list)
    fills: list[Fill] = field(default_factory=list)
    rejects: int = 0
    volume: int = 0
    fees_paid: int = 0  # cash units


@dataclass
class SimResult:
    scenario: str
    seed: int
    steps: int
    values: list[float]
    mids: list[float | None]
    records: dict[str, AgentRecord]
    fill_hash: str
    wall_seconds: float
    invariant_checks: int


def execute_actions(ex: Exchange, owner: str, actions: list) -> int:
    """Apply an agent's actions (cancels first, then orders, each group in given order).
    Returns the number of rejected / invalid actions."""
    rejects = 0
    cancels = [a for a in actions if isinstance(a, (Cancel, CancelAll))]
    orders = [a for a in actions if not isinstance(a, (Cancel, CancelAll))]
    for a in cancels:
        if isinstance(a, CancelAll):
            ex.cancel_all(owner)
        elif not ex.cancel(owner, a.oid):
            rejects += 1
    for a in orders:
        if isinstance(a, Place):
            res = ex.submit_limit(owner, a.side, a.price, a.qty, post_only=a.post_only)
        elif isinstance(a, Take):
            res = ex.submit_ioc(owner, a.side, a.qty, a.limit_price)
        else:
            rejects += 1
            continue
        rejects += res.reject is not None
    return rejects


class Simulation:
    def __init__(
        self,
        scenario: Scenario,
        agents: list[Agent],
        seed: int,
        check_invariants: bool = False,
        view_depth: int = 5,
    ) -> None:
        names = [a.name for a in agents]
        if len(set(names)) != len(names):
            raise ValueError("agent names must be unique")
        self.scenario = scenario
        self.agents = agents
        self.seed = seed
        self.check = check_invariants
        self.view_depth = view_depth
        self.ex = Exchange(fees=scenario.fees, audit=check_invariants)

        ss = np.random.SeedSequence(seed)
        n_part = sum(f.count for f in scenario.flows)
        children = ss.spawn(2 + n_part)
        self.fund = Fundamental(scenario.fundamental, np.random.default_rng(children[0]))
        self.order_rng = np.random.default_rng(children[1])
        self.participants: list[Participant] = []
        k = 2
        for spec in scenario.flows:
            for i in range(spec.count):
                name = f"{spec.type}{i}"
                cls = REGISTRY[spec.type]
                self.participants.append(cls(name, np.random.default_rng(children[k]), **spec.params))
                k += 1
        clash = set(names) & {p.name for p in self.participants}
        if clash:
            raise ValueError(f"agent names clash with participants: {clash}")
        self.fast = [p for p in self.participants if p.fast]
        self.slow = [p for p in self.participants if not p.fast]
        self.world = WorldState(t=0, value=self.fund.value, mids=deque(maxlen=256))
        self._tape_ptr = {a.name: 0 for a in agents}

    # ------------------------------------------------------------------ views
    def _view(self, agent: Agent, t: int) -> MarketView:
        ex, name = self.ex, agent.name
        start = self._tape_ptr[name]
        new = ex.tape[start:]
        self._tape_ptr[name] = len(ex.tape)
        acct = ex.account(name)
        book = ex.book
        return MarketView(
            t=t,
            bids=tuple(book.depth(Side.BUY, self.view_depth)),
            asks=tuple(book.depth(Side.SELL, self.view_depth)),
            trades=tuple(Trade(f.ts, f.price, f.qty, f.aggressor) for f in new),
            my_fills=tuple(f for f in new if f.maker == name or f.taker == name),
            position=acct.position,
            cash=acct.cash,
            open_orders=tuple(
                OpenOrder(o.oid, o.side, o.price, o.remaining) for o in book.open_orders(name)
            ),
        )

    # -------------------------------------------------------------------- run
    # ``run`` is begin -> step x N -> finish. The live demo (``mm demo``) drives the
    # same three calls one step at a time, so what it shows is exactly what we test.
    def begin(self) -> None:
        self._t0 = time.perf_counter()
        self.records = {a.name: AgentRecord(a.name) for a in self.agents}
        self.values: list[float] = []
        self.mids: list[float | None] = []
        self.checks = 0
        self.t = 0

    def step(self) -> None:
        ex, t, records = self.ex, self.t, self.records
        ex.ts = t
        v = self.fund.step(t)
        self.world.t, self.world.value = t, v

        for p in self.fast:
            p.act(ex, self.world)
        for i in self.order_rng.permutation(len(self.slow)):
            self.slow[i].act(ex, self.world)
        for i in self.order_rng.permutation(len(self.agents)):
            agent = self.agents[i]
            view = self._view(agent, t)
            s = time.perf_counter_ns()
            actions = agent.on_event(view)
            records[agent.name].latency_ns.append(time.perf_counter_ns() - s)
            records[agent.name].rejects += execute_actions(ex, agent.name, actions)

        bb, ba = ex.book.best_bid, ex.book.best_ask
        mid = (bb + ba) / 2.0 if bb is not None and ba is not None else None
        if mid is not None:
            self.world.mids.append(mid)
        self.values.append(v)
        self.mids.append(mid)
        for a in self.agents:
            acct = ex.account(a.name)
            rec = records[a.name]
            rec.pnl.append(acct.mark(v))
            rec.inventory.append(acct.position)
        if self.check:
            ex.check_invariants()
            self.checks += 1
        self.t = t + 1

    def shock(self, dv: float) -> None:
        """Move the hidden true value by ``dv`` ticks at the next step (live demo)."""
        self.fund.add_shock(self.t, dv)

    def finish(self) -> SimResult:
        ex, records = self.ex, self.records
        h = hashlib.sha256()
        for f in ex.tape:
            h.update(repr((f.ts, f.price, f.qty, f.maker_oid, f.taker_oid, f.maker, f.taker,
                           int(f.aggressor))).encode())
            for name in (f.maker, f.taker):
                if name in records:
                    records[name].fills.append(f)
        for a in self.agents:
            acct = ex.account(a.name)
            records[a.name].volume = acct.volume
            records[a.name].fees_paid = acct.fees_paid
        return SimResult(
            scenario=self.scenario.name,
            seed=self.seed,
            steps=self.t,
            values=self.values,
            mids=self.mids,
            records=records,
            fill_hash=h.hexdigest(),
            wall_seconds=time.perf_counter() - self._t0,
            invariant_checks=self.checks,
        )

    def run(self) -> SimResult:
        self.begin()
        for _ in range(self.scenario.steps):
            self.step()
        return self.finish()


__all__ = ["Simulation", "SimResult", "AgentRecord", "execute_actions", "CASH_SCALE"]

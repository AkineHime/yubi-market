"""The contract between a market-making agent and any venue (our simulator, or an
external tournament harness via ``mm.adapters.jsonl``).

An agent sees only what a real participant sees: the visible book, the anonymous
public tape, and its own fills / position / cash / open orders. It never sees the
simulator's hidden true value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from mm.core.types import Action, Fill, Side, Trade


@dataclass(frozen=True, slots=True)
class OpenOrder:
    oid: int
    side: Side
    price: int
    remaining: int


@dataclass(frozen=True, slots=True)
class MarketView:
    t: int
    bids: tuple[tuple[int, int], ...]  # (price, qty), best first
    asks: tuple[tuple[int, int], ...]
    trades: tuple[Trade, ...]  # public tape since this agent's previous view
    my_fills: tuple[Fill, ...]  # own fills since previous view
    position: int
    cash: int  # cash units (CASH_SCALE per tick*lot)
    open_orders: tuple[OpenOrder, ...]
    # Orders sent but not yet confirmed by an asynchronous venue (place or take). They
    # cannot be cancelled yet but may still fill, so the risk gate counts them as open.
    # Always empty in our simulator, which confirms every order within the step.
    in_flight: tuple[OpenOrder, ...] = ()

    @property
    def best_bid(self) -> int | None:
        return self.bids[0][0] if self.bids else None

    @property
    def best_ask(self) -> int | None:
        return self.asks[0][0] if self.asks else None

    @property
    def mid(self) -> float | None:
        bb, ba = self.best_bid, self.best_ask
        if bb is None or ba is None:
            return None
        return (bb + ba) / 2.0

    def sanity_issues(self) -> list[str]:
        """Detect malformed / adversarial snapshots. Empty list means usable."""
        issues: list[str] = []
        for name, levels, better in (("bids", self.bids, 1), ("asks", self.asks, -1)):
            last = None
            for lvl in levels:
                if len(lvl) != 2:
                    issues.append(f"{name}: malformed level")
                    continue
                p, q = lvl
                if not _is_num(p) or not _is_num(q) or p <= 0 or q <= 0:
                    issues.append(f"{name}: non-finite or non-positive level {lvl}")
                elif last is not None and (p - last) * better >= 0:
                    issues.append(f"{name}: levels not strictly ordered")
                last = p if _is_num(p) else last
        bb, ba = self.best_bid, self.best_ask
        if bb is not None and ba is not None and _is_num(bb) and _is_num(ba) and bb >= ba:
            issues.append("crossed or locked book")
        if not _is_num(self.position) or not _is_num(self.cash):
            issues.append("non-finite account state")
        return issues


def _is_num(x: object) -> bool:
    if isinstance(x, bool):
        return False
    if isinstance(x, int):
        return True
    return isinstance(x, float) and math.isfinite(x)


@runtime_checkable
class Agent(Protocol):
    name: str

    def on_event(self, view: MarketView) -> list[Action]:
        """Return the actions to apply now. Cancels are applied before new orders."""
        ...

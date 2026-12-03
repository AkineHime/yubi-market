"""Core value types.

Units (all integers, so accounting is exact):
  * price  -- ticks (1 tick = smallest price increment)
  * qty    -- lots
  * cash   -- CASH_SCALE units per tick*lot (1/100 tick), so fractional-tick fees stay exact
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

CASH_SCALE = 100  # cash units per (tick * lot)


class Side(IntEnum):
    BUY = 1
    SELL = -1

    @property
    def opposite(self) -> Side:
        return Side.SELL if self is Side.BUY else Side.BUY


@dataclass(slots=True)
class Order:
    """A resting (or incoming) limit order. ``remaining`` is mutated by matching."""

    oid: int
    owner: str
    side: Side
    price: int
    qty: int
    remaining: int
    ts: int


@dataclass(frozen=True, slots=True)
class Fill:
    """One execution between a resting maker order and an incoming taker order."""

    ts: int
    price: int
    qty: int
    maker_oid: int
    taker_oid: int
    maker: str
    taker: str
    aggressor: Side  # side of the taker

    def side_for(self, owner: str) -> Side | None:
        """The side ``owner`` traded on in this fill (None if not a party)."""
        if owner == self.taker:
            return self.aggressor
        if owner == self.maker:
            return self.aggressor.opposite
        return None


@dataclass(frozen=True, slots=True)
class Trade:
    """Anonymous public tape entry."""

    ts: int
    price: int
    qty: int
    aggressor: Side


# ---------------------------------------------------------------- agent actions


@dataclass(frozen=True, slots=True)
class Place:
    """Post a limit order. Market makers use ``post_only=True`` (rejected if it would cross)."""

    side: Side
    price: int
    qty: int
    post_only: bool = True


@dataclass(frozen=True, slots=True)
class Cancel:
    oid: int


@dataclass(frozen=True, slots=True)
class CancelAll:
    pass


@dataclass(frozen=True, slots=True)
class Take:
    """Immediate-or-cancel order: crosses the spread up to ``limit_price`` (None = any price)."""

    side: Side
    qty: int
    limit_price: int | None = None


Action = Place | Cancel | CancelAll | Take

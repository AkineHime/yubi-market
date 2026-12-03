"""Price-time priority limit order book.

Data structures:
  * per side: dict price -> deque[Order]  (FIFO queue at each level = time priority)
  * per side: sorted list of active prices (bisect; best = end for bids, start for asks)
  * oid -> Order index, and owner -> {oid: Order} index for O(1) cancel / open-order queries

Levels are few (tens), so bisect insertion into a Python list beats a tree in practice.
Self-trade prevention (STP): an incoming order never trades with its owner's resting
orders; those resting orders are cancelled instead ("cancel resting" policy).
"""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
from dataclasses import dataclass, field

from mm.core.types import Fill, Order, Side


@dataclass(slots=True)
class MatchResult:
    fills: list[Fill] = field(default_factory=list)
    remaining: int = 0
    stp_cancelled: list[Order] = field(default_factory=list)


class BookInvariantError(AssertionError):
    pass


class OrderBook:
    def __init__(self) -> None:
        self._levels: dict[Side, dict[int, deque[Order]]] = {Side.BUY: {}, Side.SELL: {}}
        self._prices: dict[Side, list[int]] = {Side.BUY: [], Side.SELL: []}
        self._orders: dict[int, Order] = {}
        self._by_owner: dict[str, dict[int, Order]] = {}

    # ------------------------------------------------------------------ queries
    def best(self, side: Side) -> int | None:
        prices = self._prices[side]
        if not prices:
            return None
        return prices[-1] if side is Side.BUY else prices[0]

    @property
    def best_bid(self) -> int | None:
        return self.best(Side.BUY)

    @property
    def best_ask(self) -> int | None:
        return self.best(Side.SELL)

    def level_qty(self, side: Side, price: int) -> int:
        q = self._levels[side].get(price)
        return sum(o.remaining for o in q) if q else 0

    def depth(self, side: Side, n: int) -> list[tuple[int, int]]:
        """Top ``n`` levels as (price, total qty), best first."""
        prices = self._prices[side]
        chosen = prices[::-1][:n] if side is Side.BUY else prices[:n]
        return [(p, self.level_qty(side, p)) for p in chosen]

    def get(self, oid: int) -> Order | None:
        return self._orders.get(oid)

    def open_orders(self, owner: str) -> list[Order]:
        return list(self._by_owner.get(owner, {}).values())

    def would_cross(self, side: Side, price: int) -> bool:
        opp = self.best(side.opposite)
        if opp is None:
            return False
        return price >= opp if side is Side.BUY else price <= opp

    def __len__(self) -> int:
        return len(self._orders)

    # ---------------------------------------------------------------- mutation
    def add_resting(self, order: Order) -> None:
        if order.remaining <= 0:
            raise ValueError("resting order must have remaining > 0")
        if order.oid in self._orders:
            raise ValueError(f"duplicate oid {order.oid}")
        if self.would_cross(order.side, order.price):
            raise ValueError("resting order would cross the book; match it first")
        levels = self._levels[order.side]
        q = levels.get(order.price)
        if q is None:
            q = levels[order.price] = deque()
            insort(self._prices[order.side], order.price)
        q.append(order)
        self._orders[order.oid] = order
        self._by_owner.setdefault(order.owner, {})[order.oid] = order

    def cancel(self, oid: int) -> Order | None:
        order = self._orders.pop(oid, None)
        if order is None:
            return None
        q = self._levels[order.side][order.price]
        q.remove(order)
        if not q:
            self._drop_level(order.side, order.price)
        self._unindex_owner(order)
        return order

    def match(
        self,
        taker_side: Side,
        qty: int,
        limit_price: int | None,
        ts: int,
        taker_oid: int,
        taker_owner: str,
    ) -> MatchResult:
        """Match an incoming order against the opposite side. Does not rest the residual."""
        res = MatchResult(remaining=qty)
        opp = taker_side.opposite
        levels = self._levels[opp]
        while res.remaining > 0:
            best = self.best(opp)
            if best is None:
                break
            if limit_price is not None and (
                (taker_side is Side.BUY and best > limit_price)
                or (taker_side is Side.SELL and best < limit_price)
            ):
                break
            q = levels[best]
            while q and res.remaining > 0:
                maker = q[0]
                if maker.owner == taker_owner:  # self-trade prevention
                    q.popleft()
                    del self._orders[maker.oid]
                    self._unindex_owner(maker)
                    res.stp_cancelled.append(maker)
                    continue
                f = min(res.remaining, maker.remaining)
                maker.remaining -= f
                res.remaining -= f
                res.fills.append(
                    Fill(ts, best, f, maker.oid, taker_oid, maker.owner, taker_owner, taker_side)
                )
                if maker.remaining == 0:
                    q.popleft()
                    del self._orders[maker.oid]
                    self._unindex_owner(maker)
            if not q:
                self._drop_level(opp, best)
        return res

    # ----------------------------------------------------------------- helpers
    def _drop_level(self, side: Side, price: int) -> None:
        del self._levels[side][price]
        prices = self._prices[side]
        prices.pop(bisect_left(prices, price))

    def _unindex_owner(self, order: Order) -> None:
        owned = self._by_owner.get(order.owner)
        if owned is not None:
            owned.pop(order.oid, None)
            if not owned:
                del self._by_owner[order.owner]

    def check_invariants(self) -> None:
        """Raise BookInvariantError if any structural invariant is violated."""
        bb, ba = self.best_bid, self.best_ask
        if bb is not None and ba is not None and bb >= ba:
            raise BookInvariantError(f"crossed book: bid {bb} >= ask {ba}")
        seen = 0
        for side in (Side.BUY, Side.SELL):
            prices = self._prices[side]
            if prices != sorted(set(prices)):
                raise BookInvariantError("price index not sorted/unique")
            if set(prices) != set(self._levels[side]):
                raise BookInvariantError("price index out of sync with levels")
            for p, q in self._levels[side].items():
                if not q:
                    raise BookInvariantError(f"empty level {side.name}@{p}")
                last_oid = None
                for o in q:
                    seen += 1
                    if o.remaining <= 0 or o.remaining > o.qty:
                        raise BookInvariantError(f"bad remaining on {o}")
                    if o.price != p or o.side is not side:
                        raise BookInvariantError(f"order {o.oid} on wrong level")
                    if self._orders.get(o.oid) is not o:
                        raise BookInvariantError(f"order {o.oid} missing from index")
                    # oids are assigned monotonically, so FIFO queues must be oid-increasing
                    if last_oid is not None and o.oid <= last_oid:
                        raise BookInvariantError("time priority violated")
                    last_oid = o.oid
        if seen != len(self._orders):
            raise BookInvariantError("oid index size mismatch")
        if sum(len(v) for v in self._by_owner.values()) != seen:
            raise BookInvariantError("owner index size mismatch")

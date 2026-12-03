"""Risk gate: the last function every action passes through before reaching the venue.

It is deliberately independent of strategy code. ``filter`` accepts *any* list of
actions (including buggy or hostile ones) and returns a list that provably keeps
these invariants:

  I1  worst-case inventory:  position + open_buys  <=  max_position
                             position - open_sells >= -max_position
      (so even if every resting order fills, |position| <= max_position)
  I2  every resting order is post-only, within the price band around the reference,
      and our own best bid stays strictly below our own best ask
  I3  per-order qty in [1, max_order_qty]; open order count <= max_open_orders
  I4  once the kill switch trips, only cancels and position-reducing IOC orders pass
  I5  a malformed market view (or no reference price) => cancel everything, nothing else

On an asynchronous venue (``instant_cancels=False``) two things can fill that the
synchronous simulator never lets fill: orders still in flight (``view.in_flight``) and
orders whose cancel we have sent but the venue has not yet applied. Both keep counting
against headroom, so I1 holds against the venue's eventual state, not just its
snapshot (docs/DEFENSE.md, "Plugging into another venue").
"""

from __future__ import annotations

from dataclasses import dataclass

from mm.agent.interface import MarketView
from mm.core.types import CASH_SCALE, Action, Cancel, CancelAll, Place, Side, Take


@dataclass(frozen=True, slots=True)
class RiskLimits:
    max_position: int = 50
    max_loss: float = 2500.0  # ticks*lots below zero, mark-to-mid
    max_drawdown: float = 4000.0  # ticks*lots below the running P&L peak
    max_order_qty: int = 20
    max_open_orders: int = 8
    price_band: int = 50  # ticks from reference price
    instant_cancels: bool = True  # False on an async venue: a cancelled order may still fill


class RiskManager:
    def __init__(self, limits: RiskLimits | None = None) -> None:
        self.limits = limits or RiskLimits()
        self.killed = False
        self.kill_reason: str | None = None
        self.peak = 0.0

    def update_kill(self, view: MarketView, mark: float | None) -> None:
        """Trip on either an absolute loss or a give-back from the P&L peak. The
        drawdown leg matters: an absolute limit alone never fires once the agent is
        in profit (docs/ai-audit.md, entry 2)."""
        if self.killed or mark is None:
            return
        pnl = view.cash / CASH_SCALE + view.position * mark
        self.peak = max(self.peak, pnl)
        if pnl <= -self.limits.max_loss:
            self.killed = True
            self.kill_reason = f"loss {pnl:.0f} breached limit {self.limits.max_loss:.0f} at t={view.t}"
        elif self.peak - pnl >= self.limits.max_drawdown:
            self.killed = True
            self.kill_reason = (f"drawdown {self.peak - pnl:.0f} from peak {self.peak:.0f} breached "
                                f"{self.limits.max_drawdown:.0f} at t={view.t}")

    def filter(self, actions: list[Action], view: MarketView, ref: float | None) -> list[Action]:
        L = self.limits
        if view.sanity_issues() or ref is None:
            return [CancelAll()] if view.open_orders else []

        # --- 1. cancels: always allowed, applied first by the venue
        live = {o.oid: o for o in view.open_orders}
        out: list[Action] = []
        cancel_all = any(isinstance(a, CancelAll) for a in actions)
        if cancel_all:
            out.append(CancelAll())
            live.clear()
        else:
            for a in actions:
                if isinstance(a, Cancel) and a.oid in live:
                    out.append(a)
                    del live[a.oid]

        # --- 2. state after cancels.  An IOC may fill fully or not at all, so we track
        # the highest and lowest position reachable: buy headroom is checked against
        # q_hi, sell headroom against q_lo (see docs/ai-audit.md, entry 1).
        q_hi = q_lo = view.position
        # everything that may still fill: live orders, orders still in flight, and, unless
        # the venue applies cancels instantly, the orders we have just cancelled
        counted = [*(view.open_orders if not L.instant_cancels else live.values()), *view.in_flight]
        open_buy = sum(o.remaining for o in counted if o.side is Side.BUY)
        open_sell = sum(o.remaining for o in counted if o.side is Side.SELL)
        own_bid = max((o.price for o in counted if o.side is Side.BUY), default=None)
        own_ask = min((o.price for o in counted if o.side is Side.SELL), default=None)
        n_open = len(counted)

        # --- 3. new orders, each clipped against remaining headroom
        for a in actions:
            if isinstance(a, Take):
                qty = min(int(a.qty), L.max_order_qty)
                # worst-case headroom always applies; when killed, IOCs must also be
                # reduce-only and never cross through flat (docs/ai-audit.md, entry 3)
                if a.side is Side.BUY:
                    room = L.max_position - q_hi - open_buy
                    if self.killed:
                        room = min(room, -q_hi)
                else:
                    room = L.max_position + q_lo - open_sell
                    if self.killed:
                        room = min(room, q_lo)
                qty = min(qty, room)
                if qty <= 0:
                    continue
                lp = a.limit_price
                if lp is None or abs(lp - ref) > L.price_band:  # never sweep blindly
                    lp = int(ref + L.price_band) if a.side is Side.BUY else max(1, int(ref - L.price_band))
                out.append(Take(a.side, qty, lp))
                if a.side is Side.BUY:
                    q_hi += qty
                else:
                    q_lo -= qty
            elif isinstance(a, Place):
                if self.killed or n_open >= L.max_open_orders:
                    continue
                price = int(a.price)
                if price <= 0 or abs(price - ref) > L.price_band:
                    continue
                qty = min(int(a.qty), L.max_order_qty)
                if a.side is Side.BUY:
                    qty = min(qty, L.max_position - q_hi - open_buy)
                    if own_ask is not None and price >= own_ask:
                        continue
                else:
                    qty = min(qty, L.max_position + q_lo - open_sell)
                    if own_bid is not None and price <= own_bid:
                        continue
                if qty <= 0:
                    continue
                out.append(Place(a.side, price, qty, post_only=True))
                n_open += 1
                if a.side is Side.BUY:
                    open_buy += qty
                    own_bid = price if own_bid is None else max(own_bid, price)
                else:
                    open_sell += qty
                    own_ask = price if own_ask is None else min(own_ask, price)
        return out

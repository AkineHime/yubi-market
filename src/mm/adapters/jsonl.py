"""JSON-lines bridge: lets any external harness (any language) drive our agent.

stdin, one JSON object per line (a market snapshot):
  {"t": 12, "bids": [[9998, 5], ...], "asks": [[10002, 3], ...],
   "trades": [{"price": 10002, "qty": 1, "aggressor": "buy"}],
   "my_fills": [{"price": 9998, "qty": 2, "side": "buy", "oid": 7}],
   "position": 2, "cash": -1999600,
   "open_orders": [{"oid": 7, "side": "buy", "price": 9998, "remaining": 3}]}

stdout, one JSON object per line:
  {"t": 12, "actions": [{"type": "cancel", "oid": 7},
                         {"type": "place", "side": "sell", "price": 10003, "qty": 5},
                         {"type": "take", "side": "sell", "qty": 2, "limit_price": 9990}]}

Malformed input never crashes the process: it is answered with a cancel_all.

Asynchronous venues (``mm serve --async-venue``): when the venue may answer a snapshot
before it has processed our previous orders, every place/take we send carries a client
id ``"cid"``. Until the venue confirms it, the order is "in flight": it cannot be
cancelled but may still fill, so the risk gate counts it as open. A cid is confirmed by
any of:
  {"acks": [3, 4]}                                     processed (accepted or rejected)
  {"open_orders": [{"oid": 9, "cid": 3, ...}]}          resting
  {"my_fills": [{"cid": 4, ...}]}                       filled
or it expires after ``ack_timeout`` snapshots (the stated latency assumption).
Cancels are also treated as unconfirmed until the order leaves ``open_orders``.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from typing import IO

from mm.agent.interface import Agent, MarketView, OpenOrder
from mm.core.types import Cancel, CancelAll, Fill, Place, Side, Take, Trade

_SIDES = {"buy": Side.BUY, "sell": Side.SELL, "b": Side.BUY, "s": Side.SELL, 1: Side.BUY, -1: Side.SELL}


def _side(x) -> Side:
    key = x.lower() if isinstance(x, str) else x
    if key not in _SIDES:
        raise ValueError(f"bad side {x!r}")
    return _SIDES[key]


def view_from_dict(d: dict, agent_name: str) -> MarketView:
    t = int(d.get("t", 0))
    fills = []
    for f in d.get("my_fills", []):
        side = _side(f["side"])
        oid = int(f.get("oid", -1))
        # express our own fill as a Fill in which we are the maker on ``side``
        fills.append(Fill(int(f.get("t", t)), f["price"], int(f["qty"]), oid, -1, agent_name, "?",
                          side.opposite))
    return MarketView(
        t=t,
        bids=tuple((lvl[0], lvl[1]) for lvl in d.get("bids", [])),
        asks=tuple((lvl[0], lvl[1]) for lvl in d.get("asks", [])),
        trades=tuple(Trade(int(x.get("t", t)), x["price"], int(x["qty"]), _side(x["aggressor"]))
                     for x in d.get("trades", [])),
        my_fills=tuple(fills),
        position=d.get("position", 0),
        cash=d.get("cash", 0),
        open_orders=tuple(OpenOrder(int(o["oid"]), _side(o["side"]), o["price"], int(o["remaining"]))
                          for o in d.get("open_orders", [])),
    )


def action_to_dict(a) -> dict:
    if isinstance(a, CancelAll):
        return {"type": "cancel_all"}
    if isinstance(a, Cancel):
        return {"type": "cancel", "oid": a.oid}
    if isinstance(a, Place):
        return {"type": "place", "side": "buy" if a.side is Side.BUY else "sell",
                "price": a.price, "qty": a.qty, "post_only": a.post_only}
    if isinstance(a, Take):
        return {"type": "take", "side": "buy" if a.side is Side.BUY else "sell",
                "qty": a.qty, "limit_price": a.limit_price}
    raise TypeError(f"unknown action {a!r}")


def handle_line(agent: Agent, line: str) -> dict:
    try:
        d = json.loads(line)
        view = view_from_dict(d, agent.name)
        actions = agent.on_event(view)
        return {"t": view.t, "actions": [action_to_dict(a) for a in actions]}
    except Exception as exc:  # noqa: BLE001 -- the bridge must never die on bad input
        return {"t": None, "actions": [{"type": "cancel_all"}], "error": f"{type(exc).__name__}: {exc}"}


class AsyncBridge:
    """Tracks orders the venue has not confirmed yet and shows them to the risk gate
    as ``MarketView.in_flight``. The agent itself must be built with
    ``RiskLimits(instant_cancels=False)`` (``mm serve --async-venue`` does this)."""

    def __init__(self, agent: Agent, ack_timeout: int = 10) -> None:
        self.agent = agent
        self.ack_timeout = ack_timeout
        self.next_cid = 1
        self.pending: dict[int, tuple[OpenOrder, int]] = {}  # cid -> (order, snapshots seen)

    def _confirm(self, d: dict) -> None:
        seen = {int(c) for c in d.get("acks", [])}
        for key in ("open_orders", "my_fills"):
            seen |= {int(x["cid"]) for x in d.get(key, []) if x.get("cid") is not None}
        for cid in list(self.pending):
            order, age = self.pending[cid]
            if cid in seen or age + 1 > self.ack_timeout:
                del self.pending[cid]
            else:
                self.pending[cid] = (order, age + 1)

    def handle(self, line: str) -> dict:
        try:
            d = json.loads(line)
            self._confirm(d)
            view = replace(view_from_dict(d, self.agent.name),
                           in_flight=tuple(o for o, _ in self.pending.values()))
            actions = []
            for a in self.agent.on_event(view):
                ad = action_to_dict(a)
                if isinstance(a, (Place, Take)):
                    cid, self.next_cid = self.next_cid, self.next_cid + 1
                    ad["cid"] = cid
                    # a take is exposed at its full size until confirmed, like a resting order
                    price = a.price if isinstance(a, Place) else a.limit_price
                    self.pending[cid] = (OpenOrder(-cid, a.side, price, a.qty), 0)
                actions.append(ad)
            return {"t": view.t, "actions": actions}
        except Exception as exc:  # noqa: BLE001 -- the bridge must never die on bad input
            return {"t": None, "actions": [{"type": "cancel_all"}], "error": f"{type(exc).__name__}: {exc}"}


def serve(agent: Agent, inp: IO[str] | None = None, out: IO[str] | None = None,
          bridge: AsyncBridge | None = None) -> None:
    inp, out = inp or sys.stdin, out or sys.stdout  # resolved at call time, not import time
    for line in inp:
        if not line.strip():
            continue
        reply = bridge.handle(line) if bridge else handle_line(agent, line)
        out.write(json.dumps(reply) + "\n")
        out.flush()

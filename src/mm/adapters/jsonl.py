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
"""

from __future__ import annotations

import json
import sys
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


def serve(agent: Agent, inp: IO[str] = sys.stdin, out: IO[str] = sys.stdout) -> None:
    for line in inp:
        if not line.strip():
            continue
        out.write(json.dumps(handle_line(agent, line)) + "\n")
        out.flush()

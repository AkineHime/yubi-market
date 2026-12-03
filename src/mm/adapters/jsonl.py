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

Change feeds: instead of a full book, a message may carry only what changed:
  {"seq": 42, "t": 13, "deltas": {"bids": [[9998, 7], [9997, 0]], "asks": []},
   "trades": [...], "my_fills": [...]}
A level with qty 0 is removed. The bridge keeps its own copy of the book. Account fields
(position, cash, open_orders) may be omitted from change messages; they are then
derived from ``my_fills``. If ``seq`` skips a number, the bridge answers
{"actions": [{"type": "cancel_all"}], "need_snapshot": true} until the next full snapshot.

Fast feeds (``mm serve --conflate``): messages that queue up while the agent is deciding
are all applied, then the agent decides once on the newest state ("covers": n).
"""

from __future__ import annotations

import json
import queue
import sys
import threading
from dataclasses import replace
from typing import IO

from mm.agent.interface import Agent, MarketView, OpenOrder
from mm.core.types import CASH_SCALE, Cancel, CancelAll, Fill, Place, Side, Take, Trade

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


class StaleBook(ValueError):
    """Our local copy of the book can no longer be trusted (no snapshot yet, or a gap)."""


class Session:
    """One connection to a venue. Keeps whatever must survive between messages: the
    local order book (for change feeds), account state, unconfirmed orders, and the
    trades and fills that arrived since the agent last decided.

    A message with ``"deltas"`` updates the local book; any other message is a full
    snapshot and replaces it. If ``seq`` numbers skip, the book may be wrong, so we
    answer ``cancel_all`` and ``"need_snapshot": true`` until a full snapshot arrives."""

    def __init__(self, agent: Agent, async_venue: bool = False, ack_timeout: int = 10, depth: int = 20) -> None:
        self.agent = agent
        self.async_venue = async_venue
        self.ack_timeout = ack_timeout
        self.depth = depth
        self.next_cid = 1
        self.pending: dict[int, tuple[OpenOrder, int]] = {}  # cid -> (order, messages seen)
        self.bids: dict[int, int] = {}
        self.asks: dict[int, int] = {}
        self.t = 0
        self.seq: int | None = None
        self.position = 0
        self.cash = 0
        self.open: dict[int, OpenOrder] = {}
        self.trades: list[Trade] = []
        self.fills: list[Fill] = []
        self.synced = False
        self.stale_reason = "no snapshot yet"

    # --- input -------------------------------------------------------------------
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

    def ingest(self, d: dict) -> None:
        if not isinstance(d, dict):
            raise ValueError("message is not a JSON object")
        if self.async_venue:
            self._confirm(d)
        seq = d.get("seq")
        part = view_from_dict({k: d[k] for k in ("t", "trades", "my_fills") if k in d} | {"t": d.get("t", self.t)},
                              self.agent.name)
        if "deltas" in d:
            if not self.synced:
                raise StaleBook(self.stale_reason)
            if seq is not None and self.seq is not None and int(seq) != self.seq + 1:
                raise StaleBook(f"sequence gap: expected {self.seq + 1}, got {seq}")
            for name, book in (("bids", self.bids), ("asks", self.asks)):
                for price, qty in d["deltas"].get(name, []):
                    if qty == 0:
                        book.pop(price, None)
                    else:
                        book[price] = qty
            self._apply_account(d)
        else:  # full snapshot: replaces everything, exactly as the stateless bridge reads it
            v = view_from_dict(d, self.agent.name)
            self.bids, self.asks = dict(v.bids), dict(v.asks)
            self.position, self.cash = v.position, v.cash
            self.open = {o.oid: o for o in v.open_orders}
            self.synced, self.stale_reason = True, ""
        if seq is not None:
            self.seq = int(seq)
        self.t = part.t
        self.trades += part.trades
        self.fills += part.my_fills

    def _apply_account(self, d: dict) -> None:
        """Change messages may omit account state; then we derive it from our fills."""
        for f in d.get("my_fills", []):
            sign = 1 if _side(f["side"]) is Side.BUY else -1
            qty = int(f["qty"])
            if "position" not in d:
                self.position += sign * qty
            if "cash" not in d:
                self.cash -= sign * qty * f["price"] * CASH_SCALE
            o = self.open.get(int(f.get("oid", -1)))
            if o is not None and "open_orders" not in d:
                left = o.remaining - qty
                if left > 0:
                    self.open[o.oid] = replace(o, remaining=left)
                else:
                    del self.open[o.oid]
        if "position" in d:
            self.position = d["position"]
        if "cash" in d:
            self.cash = d["cash"]
        if "open_orders" in d:
            self.open = {o.oid: o for o in view_from_dict({"open_orders": d["open_orders"]}, "").open_orders}

    # --- output ------------------------------------------------------------------
    def view(self) -> MarketView:
        v = MarketView(
            t=self.t,
            bids=tuple(sorted(self.bids.items(), reverse=True)[: self.depth]),
            asks=tuple(sorted(self.asks.items())[: self.depth]),
            trades=tuple(self.trades), my_fills=tuple(self.fills),
            position=self.position, cash=self.cash, open_orders=tuple(self.open.values()),
            in_flight=tuple(o for o, _ in self.pending.values()))
        self.trades, self.fills = [], []
        return v

    def decide(self) -> dict:
        if not self.synced:
            self.trades, self.fills = [], []
            return {"t": self.t, "actions": [{"type": "cancel_all"}], "need_snapshot": True,
                    "error": self.stale_reason}
        view = self.view()
        actions = []
        for a in self.agent.on_event(view):
            ad = action_to_dict(a)
            if self.async_venue and isinstance(a, (Place, Take)):
                cid, self.next_cid = self.next_cid, self.next_cid + 1
                ad["cid"] = cid
                # a take is exposed at its full size until confirmed, like a resting order
                price = a.price if isinstance(a, Place) else a.limit_price
                self.pending[cid] = (OpenOrder(-cid, a.side, price, a.qty), 0)
            actions.append(ad)
        return {"t": view.t, "actions": actions}

    def handle_batch(self, lines: list[str]) -> dict:
        """Apply every message, then decide once on the latest state. Never raises."""
        error = None
        for line in lines:
            try:
                self.ingest(json.loads(line))
            except Exception as exc:  # noqa: BLE001 -- the bridge must never die on bad input
                # the book may now be wrong: distrust it until the next full snapshot
                self.synced, error = False, f"{type(exc).__name__}: {exc}"
                self.stale_reason = error
        try:
            reply = self.decide()
        except Exception as exc:  # noqa: BLE001
            reply = {"t": None, "actions": [{"type": "cancel_all"}], "error": f"{type(exc).__name__}: {exc}"}
        if len(lines) > 1:
            reply["covers"] = len(lines)
        if error and "error" not in reply:
            reply["error"] = error
        return reply

    def handle(self, line: str) -> dict:
        return self.handle_batch([line])


class AsyncBridge(Session):
    """A session for a venue that confirms orders late (``mm serve --async-venue``). The
    agent itself must be built with ``RiskLimits(instant_cancels=False)``."""

    def __init__(self, agent: Agent, ack_timeout: int = 10) -> None:
        super().__init__(agent, async_venue=True, ack_timeout=ack_timeout)


def serve(agent: Agent, inp: IO[str] | None = None, out: IO[str] | None = None,
          bridge: Session | None = None, conflate: bool = False) -> None:
    """Answer a live stream. With ``conflate``, messages that queued up while the agent
    was deciding are all applied, but the agent decides once, on the newest state; the
    reply says how many messages it ``covers``. A lockstep harness never queues more
    than one message, so it always gets one reply per message."""
    inp, out = inp or sys.stdin, out or sys.stdout  # resolved at call time, not import time
    session = bridge or Session(agent)

    def emit(reply: dict) -> None:
        out.write(json.dumps(reply) + "\n")
        out.flush()

    if not conflate:
        for line in inp:
            if line.strip():
                emit(session.handle(line))
        return

    q: queue.Queue[str | None] = queue.Queue()

    def reader() -> None:
        for line in inp:
            if line.strip():
                q.put(line)
        q.put(None)

    threading.Thread(target=reader, daemon=True).start()
    done = False
    while not done:
        first = q.get()
        if first is None:
            break
        batch = [first]
        while True:
            try:
                nxt = q.get_nowait()
            except queue.Empty:
                break
            if nxt is None:
                done = True
                break
            batch.append(nxt)
        emit(session.handle_batch(batch))

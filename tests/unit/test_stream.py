"""Live streams: change (delta) feeds, sequence gaps, and conflation of fast feeds."""

import io
import json

from mm.adapters.jsonl import Session, serve
from mm.agent.market_maker import AdaptiveMarketMaker
from mm.core.types import CASH_SCALE

SNAP = {"seq": 1, "t": 1, "bids": [[9998, 5], [9997, 8]], "asks": [[10002, 5]], "trades": [],
        "my_fills": [], "position": 0, "cash": 0,
        "open_orders": [{"oid": 7, "side": "buy", "price": 9996, "remaining": 4}]}


class Recorder:
    """Records each view it is shown; quotes nothing."""

    name = "rec"

    def __init__(self):
        self.views = []

    def on_event(self, view):
        self.views.append(view)
        return []


def line(**kw):
    return json.dumps(kw)


def test_deltas_update_the_local_book():
    rec = Recorder()
    s = Session(rec)
    s.handle(json.dumps(SNAP))
    s.handle(line(seq=2, t=2, deltas={"bids": [[9998, 0], [9999, 3]], "asks": [[10001, 2]]}))
    v = rec.views[-1]
    assert v.bids == ((9999, 3), (9997, 8))  # 9998 removed, 9999 added, best first
    assert v.asks == ((10001, 2), (10002, 5))
    assert v.t == 2


def test_account_is_derived_from_fills_when_omitted():
    rec = Recorder()
    s = Session(rec)
    s.handle(json.dumps(SNAP))
    s.handle(line(seq=2, t=2, deltas={}, my_fills=[{"price": 9996, "qty": 3, "side": "buy", "oid": 7}]))
    v = rec.views[-1]
    assert v.position == 3 and v.cash == -3 * 9996 * CASH_SCALE
    assert [o.remaining for o in v.open_orders] == [1]
    assert len(v.my_fills) == 1
    # explicit account fields always win over derived ones
    s.handle(line(seq=3, t=3, deltas={}, position=10, cash=5, open_orders=[]))
    assert (rec.views[-1].position, rec.views[-1].cash, rec.views[-1].open_orders) == (10, 5, ())


def test_sequence_gap_pulls_quotes_until_a_snapshot():
    s = Session(AdaptiveMarketMaker())
    assert any(a["type"] == "place" for a in s.handle(json.dumps(SNAP))["actions"])
    gap = s.handle(line(seq=5, t=2, deltas={"bids": [[9999, 1]]}))
    assert gap["actions"] == [{"type": "cancel_all"}] and gap["need_snapshot"] and "gap" in gap["error"]
    # further deltas cannot repair it
    assert s.handle(line(seq=6, t=3, deltas={}))["need_snapshot"]
    # a fresh snapshot can
    back = s.handle(json.dumps({**SNAP, "seq": 7, "t": 4}))
    assert "need_snapshot" not in back and any(a["type"] == "place" for a in back["actions"])


def test_delta_before_any_snapshot_is_refused():
    out = Session(AdaptiveMarketMaker()).handle(line(seq=1, t=1, deltas={"bids": [[9998, 5]]}))
    assert out["actions"] == [{"type": "cancel_all"}] and out["need_snapshot"]


def test_bad_delta_distrusts_the_book():
    s = Session(Recorder())
    s.handle(json.dumps(SNAP))
    assert s.handle(line(seq=2, t=2, deltas={"bids": [["x"]]}))["need_snapshot"]


def test_batch_applies_everything_and_decides_once():
    rec = Recorder()
    s = Session(rec)
    trade = {"price": 10002, "qty": 1, "aggressor": "buy"}
    reply = s.handle_batch([json.dumps(SNAP),
                            line(seq=2, t=2, deltas={"asks": [[10002, 0], [10003, 4]]}, trades=[trade]),
                            line(seq=3, t=3, deltas={}, trades=[trade])])
    assert len(rec.views) == 1 and reply["covers"] == 3 and reply["t"] == 3
    v = rec.views[0]
    assert v.asks == ((10003, 4),) and len(v.trades) == 2  # no trade from a skipped message is lost
    s.handle(line(seq=4, t=4, deltas={}))
    assert rec.views[-1].trades == ()  # and none is shown twice


def test_conflating_serve_answers_every_message_once():
    msgs = [json.dumps(SNAP)] + [line(seq=i, t=i, deltas={"bids": [[9999, i]]}) for i in range(2, 200)]
    out = io.StringIO()
    serve(AdaptiveMarketMaker(), io.StringIO("\n".join(msgs) + "\n"), out, conflate=True)
    replies = [json.loads(x) for x in out.getvalue().splitlines()]
    assert sum(r.get("covers", 1) for r in replies) == len(msgs)
    assert replies[-1]["t"] == 199 and not any(r.get("need_snapshot") for r in replies)


def test_cli_streams_deltas(monkeypatch, capsys):
    import sys

    from mm.cli import main

    feed = [json.dumps(SNAP), line(seq=2, t=2, deltas={"bids": [[9999, 2]]}), line(seq=9, t=3, deltas={})]
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join(feed) + "\n"))
    assert main(["serve"]) == 0
    replies = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert [bool(r.get("need_snapshot")) for r in replies] == [False, False, True]

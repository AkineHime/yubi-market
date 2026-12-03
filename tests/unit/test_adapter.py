import io
import json

from mm.adapters.jsonl import handle_line, serve
from mm.agent.market_maker import AdaptiveMarketMaker

SNAP = {"t": 3, "bids": [[9998, 5]], "asks": [[10002, 5]],
        "trades": [{"price": 10002, "qty": 1, "aggressor": "buy"}],
        "my_fills": [], "position": 0, "cash": 0, "open_orders": []}


def test_round_trip_produces_quotes():
    out = handle_line(AdaptiveMarketMaker(), json.dumps(SNAP))
    assert out["t"] == 3
    sides = {a["side"] for a in out["actions"] if a["type"] == "place"}
    assert sides == {"buy", "sell"}


def test_bad_input_never_crashes():
    mm = AdaptiveMarketMaker()
    for line in ("not json", "{}", json.dumps({"bids": [["x", 1]]}), json.dumps({"t": 1, "trades": [{"price": 1}]})):
        out = handle_line(mm, line)
        assert out["actions"] in ([{"type": "cancel_all"}], [])


def test_serve_streams_lines():
    inp = io.StringIO(json.dumps(SNAP) + "\n\n" + json.dumps({**SNAP, "t": 4}) + "\n")
    out = io.StringIO()
    serve(AdaptiveMarketMaker(), inp, out)
    lines = [json.loads(x) for x in out.getvalue().splitlines()]
    assert [x["t"] for x in lines] == [3, 4]


# --- asynchronous venues: orders the venue has not confirmed yet ------------------

from mm.adapters.jsonl import AsyncBridge  # noqa: E402
from mm.agent.risk import RiskLimits, RiskManager  # noqa: E402
from mm.core.types import Place, Side  # noqa: E402


class GreedyBuyer:
    """Always asks for 20 lots on the bid; only the risk gate holds it back."""

    name = "greedy"

    def __init__(self):
        self.risk = RiskManager(RiskLimits(max_position=50, instant_cancels=False))

    def on_event(self, view):
        return self.risk.filter([Place(Side.BUY, 9998, 20)], view, 10_000.0)


def snap(t, **kw):
    return json.dumps({**SNAP, "t": t, "position": 40, **kw})


def bought(reply):
    return sum(a["qty"] for a in reply["actions"] if a["type"] == "place" and a["side"] == "buy")


def test_unconfirmed_orders_count_against_the_limit():
    br = AsyncBridge(GreedyBuyer(), ack_timeout=5)
    first = br.handle(snap(1))
    assert bought(first) == 10 and first["actions"][0]["cid"] == 1
    # the venue has not processed it yet: its book still shows nothing of ours
    assert bought(br.handle(snap(2))) == 0
    # confirmed and resting: now it is an ordinary open order, still counted once
    rest = [{"oid": 7, "cid": 1, "side": "buy", "price": 9998, "remaining": 10}]
    assert bought(br.handle(snap(3, open_orders=rest))) == 0
    assert not br.pending


def test_ack_or_rejection_frees_headroom():
    br = AsyncBridge(GreedyBuyer(), ack_timeout=5)
    br.handle(snap(1))
    assert bought(br.handle(snap(2, acks=[1]))) == 10  # processed (rejected): room again


def test_unconfirmed_orders_expire_after_the_timeout():
    br = AsyncBridge(GreedyBuyer(), ack_timeout=2)
    br.handle(snap(1))
    assert bought(br.handle(snap(2))) == 0
    assert bought(br.handle(snap(3))) == 0
    assert bought(br.handle(snap(4))) == 10


def test_async_bridge_survives_garbage():
    br = AsyncBridge(AdaptiveMarketMaker())
    for line in ("not json", "{}", json.dumps({"acks": ["x"]})):
        assert br.handle(line)["actions"] in ([{"type": "cancel_all"}], [])


def test_cli_async_serve_runs_the_real_agent(monkeypatch, capsys):
    import sys

    from mm.cli import main

    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(SNAP) + "\n" + json.dumps({**SNAP, "t": 4}) + "\n"))
    assert main(["serve", "--async-venue", "--ack-timeout", "3"]) == 0
    replies = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert len(replies) == 2
    places = [a for a in replies[0]["actions"] if a["type"] == "place"]
    assert places and all("cid" in a for a in places)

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

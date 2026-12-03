"""The WebSocket client against a real local WebSocket server that misbehaves."""

import asyncio
import json
import socket

import pytest
from websockets.asyncio.server import serve

from mm.adapters.jsonl import Session
from mm.adapters.ws import run_ws
from mm.agent.market_maker import AdaptiveMarketMaker

SNAP = {"seq": 1, "t": 1, "bids": [[9998, 5]], "asks": [[10002, 5]], "trades": [], "my_fills": [],
        "position": 0, "cash": 0, "open_orders": []}
FAST = (0.01, 0.05)  # reconnect backoff for tests


def places(reply):
    return [a for a in reply["actions"] if a["type"] == "place"]


async def with_server(handler, client):
    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        return await asyncio.wait_for(client(f"ws://127.0.0.1:{port}"), 10)


def test_quotes_over_websocket_and_sends_hello_first():
    seen = []

    async def handler(ws):
        seen.append(json.loads(await ws.recv()))  # the hello
        await ws.send(json.dumps(SNAP))
        seen.append(json.loads(await ws.recv()))
        await ws.send(json.dumps({"seq": 2, "t": 2, "deltas": {"bids": [[9999, 3]]}}))
        seen.append(json.loads(await ws.recv()))
        await ws.close()

    n = asyncio.run(with_server(handler, lambda url: run_ws(
        url, Session(AdaptiveMarketMaker()), hello=(json.dumps({"op": "login", "team": "x"}),))))
    assert n == 1
    assert seen[0] == {"op": "login", "team": "x"}
    assert places(seen[1]) and places(seen[2]) and seen[2]["t"] == 2


def test_reconnect_cancels_everything_and_waits_for_a_snapshot():
    conns, log = [], []

    async def handler(ws):
        conns.append(ws)
        if len(conns) == 1:
            await ws.send(json.dumps(SNAP))
            log.append(("first", json.loads(await ws.recv())))
            ws.transport.abort()  # drop without a close frame, like a network failure
            return
        log.append(("hello-after-reconnect", json.loads(await ws.recv())))
        await ws.send(json.dumps({"seq": 2, "t": 2, "deltas": {"bids": [[9999, 3]]}}))
        log.append(("delta", json.loads(await ws.recv())))
        await ws.send(json.dumps({**SNAP, "seq": 3, "t": 3}))
        log.append(("snapshot", json.loads(await ws.recv())))
        await ws.close()

    n = asyncio.run(with_server(handler, lambda url: run_ws(url, Session(AdaptiveMarketMaker()), backoff=FAST)))
    got = dict(log)
    assert n == 2
    assert places(got["first"])
    assert got["hello-after-reconnect"]["actions"] == [{"type": "cancel_all"}]
    assert got["hello-after-reconnect"]["need_snapshot"]
    assert got["delta"]["need_snapshot"]  # a change message cannot repair an unknown book
    assert places(got["snapshot"]) and "need_snapshot" not in got["snapshot"]


def test_burst_is_conflated_without_losing_messages():
    msgs = [json.dumps(SNAP)] + [json.dumps({"seq": i, "t": i, "deltas": {"bids": [[9999, i]]}})
                                 for i in range(2, 302)]

    async def handler(ws):
        for m in msgs:
            await ws.send(m)
        covered, replies = 0, []
        while covered < len(msgs):
            r = json.loads(await ws.recv())
            replies.append(r)
            covered += r.get("covers", 1)
        assert covered == len(msgs) and replies[-1]["t"] == 301
        await ws.close()

    asyncio.run(with_server(handler, lambda url: run_ws(url, Session(AdaptiveMarketMaker()))))


def test_no_reconnect_raises_on_a_drop():
    async def handler(ws):
        await ws.send(json.dumps(SNAP))
        await ws.recv()
        ws.transport.abort()

    with pytest.raises(Exception):
        asyncio.run(with_server(handler, lambda url: run_ws(url, Session(AdaptiveMarketMaker()), reconnect=False)))


def test_gives_up_after_max_retries():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()  # nothing listens here
    with pytest.raises(OSError):
        asyncio.run(asyncio.wait_for(run_ws(f"ws://127.0.0.1:{port}", Session(AdaptiveMarketMaker()),
                                            max_retries=2, backoff=FAST), 20))

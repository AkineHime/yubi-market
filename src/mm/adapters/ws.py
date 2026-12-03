"""WebSocket client: connects our agent to a venue that speaks WebSocket.

Every WebSocket message is one JSON message of the same protocol as ``mm serve``
(snapshots, change feeds, acks; see ``mm.adapters.jsonl``), and every reply goes back
as one message. The transport is the only new part; the ``Session`` is shared.

What the transport adds:
  * handshake   ``hello`` messages (login, subscribe) are sent on every connect
  * bursts      everything that queued up is applied, then the agent decides once
  * reconnects  on an abnormal close we reconnect with backoff. Our book and our
                orders may have changed while we were away, so the first thing we
                send is cancel_all, and we refuse to quote until a full snapshot
  * end         a normal close (1000 / 1001) from the venue ends the run
  * heartbeat   pings are answered by the library, so we are never dropped as idle
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, ConnectionClosedOK, InvalidHandshake

from mm.adapters.jsonl import Session

Translate = Callable[[str], str]


def _identity(msg: str) -> str:
    return msg


async def run_ws(url: str, session: Session, *, hello: tuple[str, ...] = (), conflate: bool = True,
                 reconnect: bool = True, max_retries: int | None = None, backoff: tuple[float, float] = (0.2, 5.0),
                 translate_in: Translate = _identity, translate_out: Translate = _identity) -> int:
    """Run until the venue closes normally. Returns the number of connections made.

    ``translate_in`` / ``translate_out`` map a venue's own field names to ours and back,
    so a different message format is one function, not a change to the agent."""
    connections, failures, delay = 0, 0, backoff[0]
    while True:
        try:
            async with connect(url) as ws:
                connections += 1
                failures, delay = 0, backoff[0]
                for msg in hello:
                    await ws.send(msg)
                if connections > 1:  # we were away: nothing we believed is safe
                    session.synced, session.stale_reason = False, "reconnected: waiting for snapshot"
                    await ws.send(translate_out(json.dumps(
                        {"t": session.t, "actions": [{"type": "cancel_all"}], "need_snapshot": True,
                         "error": session.stale_reason})))
                await _pump(ws, session, conflate, translate_in, translate_out)
            return connections  # the context exited without an error: closed normally
        except ConnectionClosedOK:
            return connections
        except (ConnectionClosed, OSError, InvalidHandshake, TimeoutError) as exc:
            if not reconnect:
                raise
            failures += 1
            if max_retries is not None and failures > max_retries:
                raise
            await asyncio.sleep(delay)
            delay = min(delay * 2, backoff[1])


async def _pump(ws, session: Session, conflate: bool, translate_in: Translate, translate_out: Translate) -> None:
    inbox: asyncio.Queue[str | None] = asyncio.Queue()
    closed: list[BaseException] = []

    async def reader() -> None:
        try:
            async for raw in ws:
                inbox.put_nowait(translate_in(raw.decode() if isinstance(raw, bytes) else raw))
        except ConnectionClosed as exc:
            closed.append(exc)
        finally:
            inbox.put_nowait(None)

    task = asyncio.create_task(reader())
    try:
        while True:
            first = await inbox.get()
            if first is None:
                break
            batch, done = [first], False
            while conflate and not inbox.empty():
                nxt = inbox.get_nowait()
                if nxt is None:
                    done = True
                    break
                batch.append(nxt)
            await ws.send(translate_out(json.dumps(session.handle_batch(batch))))
            if done:
                break
    finally:
        task.cancel()
    if closed:
        raise closed[0]

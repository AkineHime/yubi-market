"""``mm demo``: watch the market maker trade, live, in a browser.

A background thread runs the same simulator and agent we test and benchmark, one step
at a time, and streams each step to the page with Server-Sent Events. Buttons on the
page inject events (a flash crash, a price spike, a wave of informed traders) so a
viewer can see how the agent reacts. Standard library only, no internet needed.

  GET  /          the dashboard
  GET  /state     recent history, for a page that has just (re)loaded
  GET  /events    the live stream (text/event-stream)
  POST /control   {"cmd": "crash" | "spike" | "toxic" | "pause" | "resume" | "speed" | "reset", "value": ...}
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from mm.agent.market_maker import AdaptiveMarketMaker
from mm.live.telemetry import Narrator, frame, public
from mm.sim.engine import Simulation
from mm.sim.flow import InformedTrader
from mm.sim.scenario import scenario_from_dict

PAGE = Path(__file__).with_name("demo.html")

# An ordinary, lively market: resting liquidity, noise traders, a few informed traders,
# a fast sniper and momentum chasers. The buttons make it hostile on demand.
DEMO_WORLD = scenario_from_dict({
    "name": "demo",
    "description": "Live demo market",
    "steps": 10**9,
    "fundamental": {"sigma": 0.8},
    "flow": [
        {"type": "background", "levels": 5, "size": 5, "offset": 2.0},
        {"type": "noise", "rate": 1.0},
        {"type": "informed", "rate": 0.15, "edge": 1.5, "max_size": 4},
        {"type": "sniper", "edge": 3.0},
        {"type": "momentum", "rate": 0.2},
    ],
})

CRASH, REBOUND, REBOUND_AFTER, SPIKE = -120.0, 60.0, 40, 80.0
TOXIC_STEPS, TOXIC_RATE, TOXIC_EDGE = 300, 0.9, 0.5
HISTORY = 600
SPEEDS = (2, 5, 10, 20, 50)


class DemoRunner:
    """Owns the simulation. All access goes through ``lock``."""

    def __init__(self, seed: int = 1, speed: int = 10) -> None:
        self.lock = threading.Lock()
        self.subscribers: set[queue.Queue] = set()
        self.speed = speed
        self.paused = False
        self._stop = threading.Event()
        self.reset(seed)

    # ------------------------------------------------------------------ state
    def reset(self, seed: int) -> None:
        with self.lock:
            self.seed = seed
            self.agent = AdaptiveMarketMaker("ours")
            self.sim = Simulation(DEMO_WORLD, [self.agent], seed)
            self.sim.begin()
            self.narrator = Narrator()
            self.history: deque[dict] = deque(maxlen=HISTORY)
            self.restore_at: int | None = None
            self.saved: list[tuple[InformedTrader, float, float]] = []
        self._broadcast({"reset": True, "seed": seed})

    def snapshot(self) -> dict:
        with self.lock:
            return {"history": list(self.history), "log": self.narrator.log[-60:],
                    "paused": self.paused, "speed": self.speed, "seed": self.seed, "speeds": SPEEDS}

    # ------------------------------------------------------------------- loop
    def tick(self) -> dict:
        with self.lock:
            sim = self.sim
            if self.restore_at is not None and sim.t >= self.restore_at:
                for p, rate, edge in self.saved:
                    p.rate, p.edge = rate, edge
                self.saved, self.restore_at = [], None
                self.narrator.note(sim.t, "The informed traders have gone quiet again.")
            start = len(sim.ex.tape)
            sim.step()
            fr = frame(sim, self.agent, start)
            events = self.narrator.update(fr)
            pub = public(fr)
            pub["events"] = events
            self.history.append(pub)
        self._broadcast(pub)
        return pub

    def run_forever(self) -> None:
        while not self._stop.is_set():
            began = time.perf_counter()
            if not self.paused:
                self.tick()
            self._stop.wait(max(0.0, 1.0 / self.speed - (time.perf_counter() - began)))

    def stop(self) -> None:
        self._stop.set()

    # --------------------------------------------------------------- controls
    def control(self, cmd: str, value=None) -> dict:
        if cmd == "reset":
            self.reset(int(value) if value is not None else self.seed + 1)
            return {"ok": True, "seed": self.seed}
        with self.lock:
            sim, t = self.sim, self.sim.t
            if cmd == "crash":
                sim.shock(CRASH)
                sim.fund.add_shock(t + REBOUND_AFTER, REBOUND)
                ev = self.narrator.note(t, f"Flash crash triggered: the true price falls {-CRASH:.0f} ticks now "
                                           f"and recovers half of it {REBOUND_AFTER} steps later.")
            elif cmd == "spike":
                sim.shock(SPIKE)
                ev = self.narrator.note(t, f"Price spike triggered: the true price jumps {SPIKE:.0f} ticks.")
            elif cmd == "toxic":
                if not self.saved:
                    for p in sim.participants:
                        if isinstance(p, InformedTrader):
                            self.saved.append((p, p.rate, p.edge))
                            p.rate, p.edge = TOXIC_RATE, TOXIC_EDGE
                self.restore_at = t + TOXIC_STEPS
                ev = self.narrator.note(t, f"Informed traders unleashed for {TOXIC_STEPS} steps: they trade on "
                                           "almost every step whenever our price is even slightly wrong.")
            elif cmd == "pause":
                self.paused = True
                return {"ok": True}
            elif cmd == "resume":
                self.paused = False
                return {"ok": True}
            elif cmd == "speed":
                self.speed = int(value) if int(value) in SPEEDS else self.speed
                return {"ok": True, "speed": self.speed}
            else:
                return {"ok": False, "error": f"unknown command {cmd!r}"}
        self._broadcast({"events": [ev], "note": True})
        return {"ok": True}

    # ------------------------------------------------------------- streaming
    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=2000)
        with self.lock:
            self.subscribers.add(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self.lock:
            self.subscribers.discard(q)

    def _broadcast(self, msg: dict) -> None:
        data = json.dumps(msg)
        for q in list(self.subscribers):
            try:
                q.put_nowait(data)
            except queue.Full:  # a stalled browser tab must not stall the market
                pass


def make_handler(runner: DemoRunner):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:  # keep the terminal quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/state":
                self._send(200, json.dumps(runner.snapshot()).encode(), "application/json")
            elif self.path == "/events":
                self._stream()
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            if self.path != "/control":
                self._send(404, b"not found", "text/plain")
                return
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                reply = runner.control(str(body.get("cmd")), body.get("value"))
            except (ValueError, TypeError) as exc:
                reply = {"ok": False, "error": str(exc)}
            self._send(200 if reply.get("ok") else 400, json.dumps(reply).encode(), "application/json")

        def _stream(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            q = runner.subscribe()
            try:
                while True:
                    try:
                        data = q.get(timeout=10)
                        self.wfile.write(f"data: {data}\n\n".encode())
                    except queue.Empty:
                        self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass
            finally:
                runner.unsubscribe(q)

    return Handler


def serve_demo(host: str = "127.0.0.1", port: int = 8000, seed: int = 1, speed: int = 10,
               open_browser: bool = True) -> None:
    runner = DemoRunner(seed=seed, speed=speed)
    server = ThreadingHTTPServer((host, port), make_handler(runner))
    server.daemon_threads = True
    threading.Thread(target=runner.run_forever, daemon=True).start()
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"Live demo at {url}  (Ctrl+C to stop)", flush=True)
    if open_browser:
        import webbrowser

        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        runner.stop()
        server.server_close()

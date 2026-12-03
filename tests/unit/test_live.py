"""Live demo: telemetry, narration, the runner's controls, and the HTTP/stream endpoints."""

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from mm.agent.market_maker import AdaptiveMarketMaker
from mm.live.demo import CRASH, DemoRunner, make_handler
from mm.live.telemetry import Narrator, classify, frame
from mm.sim.engine import Simulation
from mm.sim.scenario import load_all


def scenario(name):
    return next(s for s in load_all() if s.name == name)


def test_step_by_step_equals_run():
    sc = scenario("toxic").with_steps(400)
    whole = Simulation(sc, [AdaptiveMarketMaker()], 5).run()
    sim = Simulation(sc, [AdaptiveMarketMaker()], 5)
    sim.begin()
    for _ in range(400):
        sim.step()
    assert sim.finish().fill_hash == whole.fill_hash


def test_state_is_read_only():
    """Asking the agent what it thinks must never change what it does."""
    sc = scenario("toxic").with_steps(300)
    plain = Simulation(sc, [AdaptiveMarketMaker()], 9).run().fill_hash
    ag = AdaptiveMarketMaker()
    sim = Simulation(sc, [ag], 9)
    sim.begin()
    for _ in range(300):
        n = len(sim.ex.tape)
        sim.step()
        frame(sim, ag, n)
    assert sim.finish().fill_hash == plain


def test_frame_reports_our_quotes_and_fills():
    ag = AdaptiveMarketMaker()
    sim = Simulation(scenario("calm").with_steps(200), [ag], 3)
    sim.begin()
    fills = 0
    for _ in range(200):
        n = len(sim.ex.tape)
        sim.step()
        fr = frame(sim, ag, n)
        fills += len(fr["fills"])
        if fr["bid"] is not None and fr["ask"] is not None:
            assert fr["bid"] < fr["ask"]
            assert any(row[2] for row in fr["book"]["bids"] + fr["book"]["asks"])
    assert fills > 0 and fr["pos"] == sim.ex.account(ag.name).position


def test_flash_crash_is_narrated():
    ag, nar = AdaptiveMarketMaker(), Narrator()
    sim = Simulation(scenario("flash_crash"), [ag], 1000)
    sim.begin()
    for _ in range(1700):
        n = len(sim.ex.tape)
        sim.step()
        nar.update(frame(sim, ag, n))
    crash = [e for e in nar.log if 1500 <= e["t"] <= 1530 and e["mode"] == "jump"]
    assert crash and "drop" in crash[0]["text"]
    assert any(e["mode"] == "defensive" for e in nar.log if e["t"] >= 1500)
    assert nar.log[0]["mode"] == "normal"


def test_classify_priorities():
    base = {"killed": False, "stale": 0, "jump": False, "toxicity": 0.0, "limit": 50}
    assert classify(base, 0) == "normal"
    assert classify(base, 30) == "leaning"
    assert classify({**base, "toxicity": 0.5}, 30) == "defensive"
    assert classify({**base, "toxicity": 0.5, "jump": True}, 30) == "jump"
    assert classify({**base, "jump": True, "stale": 2}, 0) == "blind"
    assert classify({**base, "killed": True, "stale": 2}, 0) == "killed"


def test_runner_controls():
    r = DemoRunner(seed=2)
    for _ in range(30):
        r.tick()
    v = r.sim.values[-1]
    assert r.control("crash")["ok"]
    r.tick()
    assert r.sim.values[-1] < v + CRASH / 2  # the true price fell by most of the crash
    assert r.control("toxic")["ok"]
    assert r.saved and all(p.rate == 0.9 for p, _, _ in r.saved)
    r.restore_at = r.sim.t  # end the wave now
    r.tick()
    assert not r.saved
    assert r.control("speed", 50)["speed"] == 50
    assert r.control("speed", 7)["speed"] == 50  # not an offered speed: ignored
    assert not r.control("explode")["ok"]
    assert r.control("reset", 11)["seed"] == 11 and r.sim.t == 0


@pytest.fixture
def server():
    r = DemoRunner(seed=4)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(r))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield r, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read())


def test_http_page_state_control_and_stream(server):
    r, base = server
    with urllib.request.urlopen(base + "/", timeout=5) as resp:
        assert b"Our market maker, live" in resp.read()
    for _ in range(5):
        r.tick()
    with urllib.request.urlopen(base + "/state", timeout=5) as resp:
        st = json.loads(resp.read())
    assert len(st["history"]) == 5 and "_state" not in st["history"][0]
    assert post(base + "/control", {"cmd": "spike"})["ok"]

    got = []
    with urllib.request.urlopen(base + "/events", timeout=5) as resp:
        threading.Thread(target=lambda: [r.tick() for _ in range(3)], daemon=True).start()
        while len(got) < 3:
            line = resp.readline().decode().strip()
            if line.startswith("data: "):
                msg = json.loads(line[6:])
                if "t" in msg:
                    got.append(msg)
    assert [m["t"] for m in got] == sorted(m["t"] for m in got) and all("mode" in m for m in got)


def test_http_rejects_bad_control(server):
    _, base = server
    with pytest.raises(urllib.error.HTTPError) as err:
        post(base + "/control", {"cmd": "nope"})
    assert err.value.code == 400

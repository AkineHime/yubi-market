"""Command line entry point.

  mm run        full evaluation (invariants, determinism, benchmark, tournament) -> reports/
  mm calibrate  grid search on TRAIN seeds only
  mm serve      JSON-lines bridge for an external tournament harness (stdin -> stdout)
  mm ws URL     the same bridge over a WebSocket, with reconnects
  mm demo       live dashboard in the browser: watch the agent and trigger market events
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _table(report: dict) -> str:
    lines = [f"{'scenario':14s} {'agent':9s} {'P&L (95% CI)':>26s} {'Sharpe':>7s} {'MaxDD':>7s} {'|inv|':>5s}"]
    for sc, agents in report["benchmark"].items():
        for a in ("adaptive", "naive_as", "fixed"):
            d = agents.get(a)
            if not d:
                continue
            p = d["pnl"]
            lines.append(f"{sc:14s} {a:9s} {p['mean']:8.0f} [{p['lo']:7.0f},{p['hi']:7.0f}] "
                         f"{d['sharpe']['mean']:7.1f} {d['max_drawdown']['mean']:7.0f} "
                         f"{d['mean_abs_inventory']['mean']:5.1f}")
    return "\n".join(lines)


def cmd_run(args) -> int:
    from mm.pipeline import full_run
    from mm.report import render_html

    rep = full_run(n_seeds=args.seeds, n_random=args.random_worlds, tour_seeds=args.tour_seeds,
                   steps=args.steps, workers=args.workers)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, indent=2, default=float), encoding="utf-8")
    (out / "report.html").write_text(render_html(rep), encoding="utf-8")
    print()
    print(_table(rep))
    perf, inv = rep["performance"], rep["invariants"]
    print(f"\ninvariants: {inv['step_checks']} step checks across {inv['runs']} runs, "
          f"{len(inv['violations'])} violations | deterministic: {rep['determinism']['identical']}")
    print(f"agent decision latency: p50 {perf['adaptive_latency_p50_us']:.1f} us, "
          f"p99 {perf['adaptive_latency_p99_us']:.1f} us | "
          f"{perf['sim_steps'] / perf['wall_seconds']:,.0f} sim steps/s across {perf['runs']} runs")
    print("tournament:", ", ".join(f"{s['agent']} (Sharpe {s['mean_sharpe']:.1f}, wins {s['round_wins']})"
                                   for s in rep["tournament"]["standings"]))
    print(f"\nreport: {out / 'report.html'}  ({rep['meta']['total_wall_seconds']:.1f}s total)")
    return 0


def cmd_calibrate(args) -> int:
    from mm.calibrate import calibrate
    from mm.sim.scenario import load_all

    scored = calibrate(load_all(), steps=args.steps, workers=args.workers)
    for score, combo in scored[: args.top]:
        print(f"{score:.3f}  {combo}")
    return 0


def cmd_serve(args) -> int:
    from mm.adapters.jsonl import Session, serve
    from mm.agent.market_maker import AdaptiveMarketMaker, MMConfig
    from mm.agent.risk import RiskLimits

    config = MMConfig(risk=RiskLimits(instant_cancels=False)) if args.async_venue else None
    agent = AdaptiveMarketMaker(args.name, config)
    session = Session(agent, async_venue=args.async_venue, ack_timeout=args.ack_timeout)
    serve(agent, bridge=session, conflate=args.conflate)
    return 0


def cmd_ws(args) -> int:
    import asyncio

    from mm.adapters.jsonl import Session
    from mm.adapters.ws import run_ws
    from mm.agent.market_maker import AdaptiveMarketMaker, MMConfig
    from mm.agent.risk import RiskLimits

    config = MMConfig(risk=RiskLimits(instant_cancels=False)) if args.async_venue else None
    session = Session(AdaptiveMarketMaker(args.name, config), async_venue=args.async_venue,
                      ack_timeout=args.ack_timeout)
    asyncio.run(run_ws(args.url, session, hello=tuple(args.hello), conflate=not args.no_conflate,
                       reconnect=not args.no_reconnect, max_retries=args.max_retries))
    return 0


def cmd_demo(args) -> int:
    from mm.live.demo import serve_demo

    serve_demo(args.host, args.port, seed=args.seed, speed=args.speed, open_browser=not args.no_browser)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="full evaluation, writes reports/report.{json,html}")
    r.add_argument("--seeds", type=int, default=20, help="holdout seeds per scenario")
    r.add_argument("--random-worlds", type=int, default=30, help="unseen randomly generated worlds")
    r.add_argument("--tour-seeds", type=int, default=5)
    r.add_argument("--steps", type=int, default=None, help="override steps per run")
    r.add_argument("--workers", type=int, default=None)
    r.add_argument("--out", default="reports")
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("calibrate", help="grid search on TRAIN seeds")
    c.add_argument("--steps", type=int, default=2000)
    c.add_argument("--workers", type=int, default=None)
    c.add_argument("--top", type=int, default=10)
    c.set_defaults(func=cmd_calibrate)

    s = sub.add_parser("serve", help="JSON-lines agent bridge on stdin/stdout")
    s.add_argument("--name", default="adaptive")
    s.add_argument("--async-venue", action="store_true",
                   help="venue may confirm orders and cancels late: count them until confirmed")
    s.add_argument("--ack-timeout", type=int, default=10, help="messages before an unconfirmed order expires")
    s.add_argument("--conflate", action="store_true",
                   help="when messages queue up, apply them all and decide once on the newest state")
    s.set_defaults(func=cmd_serve)

    w = sub.add_parser("ws", help="connect the agent to a WebSocket venue (same JSON protocol as serve)")
    w.add_argument("url", help="e.g. ws://host:8080/agent")
    w.add_argument("--name", default="adaptive")
    w.add_argument("--hello", action="append", default=[], metavar="JSON",
                   help="message to send on every connect (login / subscribe); repeatable")
    w.add_argument("--async-venue", action="store_true", help="count unconfirmed orders and cancels")
    w.add_argument("--ack-timeout", type=int, default=10)
    w.add_argument("--no-conflate", action="store_true", help="decide on every message, even in a burst")
    w.add_argument("--no-reconnect", action="store_true", help="exit on any disconnect")
    w.add_argument("--max-retries", type=int, default=None, help="consecutive failed reconnects before giving up")
    w.set_defaults(func=cmd_ws)

    d = sub.add_parser("demo", help="live dashboard: watch the agent trade and trigger market events")
    d.add_argument("--port", type=int, default=8000)
    d.add_argument("--host", default="127.0.0.1")
    d.add_argument("--seed", type=int, default=1)
    d.add_argument("--speed", type=int, default=10, choices=(2, 5, 10, 20, 50), help="steps per second")
    d.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    d.set_defaults(func=cmd_demo)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

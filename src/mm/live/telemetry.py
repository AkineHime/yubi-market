"""Turn the simulation into frames a person can follow: what the market did, what our
agent believed, what it did, and a plain-English line whenever its behaviour changes.

Used by the live demo (``mm demo``) and by the report's step-by-step walkthrough, so
both tell the same story from the same code.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from mm.agent.market_maker import AdaptiveMarketMaker
from mm.core.types import Side
from mm.sim.engine import Simulation

# The agent's behaviour, from most to least urgent. Each has a short label for badges
# and a sentence template for the event log.
MODES = {
    "killed": "Kill switch",
    "blind": "One-sided market",
    "jump": "Sudden move",
    "defensive": "Toxic flow",
    "leaning": "Reducing position",
    "normal": "Normal quoting",
}

TOXIC = 0.25  # toxicity score above which we call the flow "toxic"
LEAN = 0.5  # fraction of the position limit above which we call it "leaning"


def classify(st: dict, position: int) -> str:
    if st["killed"]:
        return "killed"
    if st["stale"]:
        return "blind"
    if st["jump"]:
        return "jump"
    if st["toxicity"] >= TOXIC:
        return "defensive"
    if abs(position) >= LEAN * st["limit"]:
        return "leaning"
    return "normal"


def _r(x: float | None, nd: int = 1) -> float | None:
    return None if x is None else round(float(x), nd)


def frame(sim: Simulation, agent: AdaptiveMarketMaker, tape_from: int, depth: int = 6) -> dict:
    """Everything about the step that just ran, for a chart or a log."""
    ex, name = sim.ex, agent.name
    st = agent.state()
    acct = ex.account(name)
    own_b: dict[int, int] = {}
    own_a: dict[int, int] = {}
    for o in ex.book.open_orders(name):
        book_side = own_b if o.side is Side.BUY else own_a
        book_side[o.price] = book_side.get(o.price, 0) + o.remaining
    bid = max(own_b) if own_b else None
    ask = min(own_a) if own_a else None
    fills = []
    for f in ex.tape[tape_from:]:
        side = f.side_for(name)
        if side is not None:
            fills.append({"side": "buy" if side is Side.BUY else "sell", "price": f.price, "qty": f.qty})
    t = sim.t - 1
    mid = sim.mids[-1] if sim.mids else None
    return {
        "t": t,
        "value": _r(sim.values[-1]),
        "mid": _r(mid),
        "fair": _r(st["fair"]),
        "bid": bid,
        "ask": ask,
        "bid_qty": own_b.get(bid, 0),
        "ask_qty": own_a.get(ask, 0),
        "book": {  # [price, total size, of which ours]
            "bids": [[p, q, own_b.get(p, 0)] for p, q in ex.book.depth(Side.BUY, depth)],
            "asks": [[p, q, own_a.get(p, 0)] for p, q in ex.book.depth(Side.SELL, depth)],
        },
        "fills": fills,
        "pos": acct.position,
        "limit": st["limit"],
        "pnl": _r(acct.mark(sim.values[-1])),
        "tox": _r(st["toxicity"], 3),
        "sigma": _r(st["sigma"], 2),
        "imb": _r(st["imbalance"], 3),
        "half_spread": _r(st["half_spread"]),
        "mode": classify(st, acct.position),
        "kill_reason": st["kill_reason"],
        "_state": st,  # full detail for narration; dropped before sending
    }


@dataclass
class Narrator:
    """Emits a sentence when the agent's behaviour changes. A new mode must hold for a
    few steps before it is announced, so the log does not flicker. The kill switch and
    sudden moves are announced on the step they happen, so the text describes the
    move that triggered them."""

    settle: dict[str, int] = field(default_factory=lambda: {"killed": 1, "jump": 1, "blind": 5})
    default_settle: int = 3
    min_jump: float = 8.0  # ticks: smaller sudden moves are handled silently
    announced: str | None = None
    candidate: str | None = None
    count: int = 0
    flat_noted: bool = False
    log: list[dict] = field(default_factory=list)

    def update(self, fr: dict) -> list[dict]:
        mode, out = fr["mode"], []
        if mode == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = mode, 1
        due = mode != self.announced and self.count >= self.settle.get(mode, self.default_settle)
        if due and mode == "jump" and abs(fr["_state"]["last_move"]) < self.min_jump:
            due = False  # small jumps still widen the spread, but are not worth a sentence
        if due:
            out.append({"t": fr["t"], "mode": mode, "text": explain(mode, fr)})
            self.announced = mode
        if mode == "killed" and fr["pos"] == 0 and not self.flat_noted:
            self.flat_noted = True
            out.append({"t": fr["t"], "mode": mode,
                        "text": "Position is back to zero. The agent stays out of the market until it is reset."})
        self.log.extend(out)
        return out

    def note(self, t: int, text: str) -> dict:
        ev = {"t": t, "mode": "event", "text": text}
        self.log.append(ev)
        return ev


def explain(mode: str, fr: dict) -> str:
    st, pos, lim = fr["_state"], fr["pos"], fr["limit"]
    spread = 2 * st["half_spread"] if st["half_spread"] is not None else None
    size = min(st["bid_qty"], st["ask_qty"]) if st["bid_qty"] and st["ask_qty"] else max(st["bid_qty"], st["ask_qty"])
    if mode == "normal":
        return (f"Calm market. Quoting both sides around a fair price of {st['fair']:.1f}"
                + (f", {spread:.1f} ticks apart, {size} lots each." if spread is not None else "."))
    if mode == "defensive":
        return (f"Toxic flow (score {st['toxicity']:.2f}): the traders hitting us seem to know where the price "
                f"is going. Widening the spread" + (f" to {spread:.1f} ticks" if spread is not None else "")
                + f" and cutting size to {size} lots.")
    if mode == "jump":
        move = st["last_move"]
        return (f"Sudden {'drop' if move < 0 else 'rise'} of {abs(move):.0f} tick{'' if round(abs(move)) == 1 else 's'}. Doubling the spread for "
                f"20 steps so fast traders cannot pick off quotes at the old price.")
    if mode == "leaning":
        direction = "down to sell" if pos > 0 else "up to buy"
        return (f"Holding {abs(pos)} lots {'long' if pos > 0 else 'short'} ({abs(pos) * 100 // lim}% of the "
                f"{lim}-lot limit). Shifting both quotes {direction} back toward flat.")
    if mode == "blind":
        return ("Only one side of the market is visible. Still quoting, but wider, with the fair price kept "
                "on the right side of the visible orders, until both sides come back.")
    if mode == "killed":
        return (f"Kill switch: {fr['kill_reason']}. All orders cancelled; now only reducing the position, "
                f"a few lots at a time, never adding risk.")
    return mode


def public(fr: dict) -> dict:
    return {k: v for k, v in fr.items() if not k.startswith("_")}


# ----------------------------------------------------------------------- report
GROUPS = {  # the report shows four plain behaviours instead of six internal modes
    "normal": "quoting", "defensive": "defending", "jump": "defending",
    "leaning": "reducing", "blind": "defending", "killed": "standing_back",
}
KEEP = ("t", "value", "mid", "bid", "ask", "pos", "pnl", "tox", "mode", "fills")


def trace(scenario, seed: int, window: tuple[int, int] | None = None) -> dict:
    """Run our agent alone through ``scenario`` and describe what it did: share of time
    in each behaviour, typical spread, trading activity, and (inside ``window``)
    every step plus the narrated events."""
    ag, nar = AdaptiveMarketMaker(), Narrator()
    sim = Simulation(scenario, [ag], seed)
    sim.begin()
    share = dict.fromkeys(("quoting", "defending", "reducing", "standing_back"), 0)
    spreads, fills, lots, worst, steps = [], 0, 0, 0, []
    for _ in range(scenario.steps):
        n = len(sim.ex.tape)
        sim.step()
        fr = frame(sim, ag, n)
        nar.update(fr)
        share[GROUPS[fr["mode"]]] += 1
        if fr["bid"] is not None and fr["ask"] is not None:
            spreads.append(fr["ask"] - fr["bid"])
        fills += len(fr["fills"])
        lots += sum(f["qty"] for f in fr["fills"])
        worst = max(worst, abs(fr["pos"]))
        if window and window[0] <= fr["t"] < window[1]:
            steps.append({k: fr[k] for k in KEEP})
    total = max(1, scenario.steps)
    spreads.sort()
    out = {
        "seed": seed, "steps": scenario.steps,
        "share": {k: v / total for k, v in share.items()},
        "median_spread": spreads[len(spreads) // 2] if spreads else None,
        "trades": fills, "lots": lots, "max_abs_position": worst,
        "limit": ag.cfg.risk.max_position,
        "final_pnl": sim.ex.account(ag.name).mark(sim.values[-1]),
        "killed": ag.risk.kill_reason,
    }
    if window:
        out["window"] = list(window)
        out["frames"] = steps
        out["events"] = [e for e in nar.log if window[0] <= e["t"] < window[1]]
    return out

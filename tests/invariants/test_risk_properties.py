"""The risk gate must hold its invariants for ANY action list a strategy could emit,
including buggy or hostile ones, and for every possible IOC outcome.

This test would have caught docs/ai-audit.md entry 1 (sell headroom computed from the
assumed post-IOC position instead of the worst case)."""

from dataclasses import replace

from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

from mm.agent.interface import MarketView, OpenOrder
from mm.agent.risk import RiskLimits, RiskManager
from mm.core.types import Cancel, CancelAll, Place, Side, Take

L = RiskLimits(max_position=50, max_order_qty=20, max_open_orders=8, price_band=50)
REF = 10_000

sides = st.sampled_from([Side.BUY, Side.SELL])
place = st.builds(Place, sides, st.integers(REF - 80, REF + 80), st.integers(-5, 60), st.booleans())
take = st.builds(Take, sides, st.integers(-5, 60), st.one_of(st.none(), st.integers(REF - 200, REF + 200)))
cancel = st.builds(Cancel, st.integers(1, 12))
actions = st.lists(st.one_of(place, take, cancel, st.just(CancelAll())), max_size=12)


@st.composite
def states(draw):
    q = draw(st.integers(-L.max_position, L.max_position))
    orders, flying, ob, os_ = [], [], 0, 0
    for oid in range(1, draw(st.integers(0, 6)) + 1):
        side = draw(sides)
        rem = draw(st.integers(1, 15))
        if side is Side.BUY and q + ob + rem > L.max_position:
            continue
        if side is Side.SELL and q - os_ - rem < -L.max_position:
            continue
        px = draw(st.integers(REF - 40, REF - 1)) if side is Side.BUY else draw(st.integers(REF + 1, REF + 40))
        if draw(st.booleans()) and draw(st.booleans()):  # ~1 in 4 sent but not yet confirmed
            flying.append(OpenOrder(-oid, side, px, rem))
        else:
            orders.append(OpenOrder(oid, side, px, rem))
        ob += rem if side is Side.BUY else 0
        os_ += rem if side is Side.SELL else 0
    return q, tuple(orders), tuple(flying)


def mkview(q, orders, flying=()):
    return MarketView(t=1, bids=((REF - 1, 5),), asks=((REF + 1, 5),), trades=(), my_fills=(),
                      position=q, cash=0, open_orders=orders, in_flight=flying)


def post_state(q, orders, out, flying=(), instant=True):
    """Everything that can still fill after ``out``: on an async venue (instant=False)
    cancelled orders and in-flight orders may both fill before the venue catches up."""
    live = {o.oid: o for o in orders}
    for a in out:
        if not instant:
            break
        if isinstance(a, CancelAll):
            live.clear()
        elif isinstance(a, Cancel):
            live.pop(a.oid, None)
    live.update({o.oid: o for o in flying})
    new = [a for a in out if isinstance(a, Place)]
    takes = [a for a in out if isinstance(a, Take)]
    ob = sum(o.remaining for o in live.values() if o.side is Side.BUY) + sum(a.qty for a in new if a.side is Side.BUY)
    os_ = sum(o.remaining for o in live.values() if o.side is Side.SELL) + sum(a.qty for a in new if a.side is Side.SELL)
    q_hi = q + sum(a.qty for a in takes if a.side is Side.BUY)  # every buy IOC fills, no sell IOC fills
    q_lo = q - sum(a.qty for a in takes if a.side is Side.SELL)  # and the reverse
    return live, new, takes, ob, os_, q_hi, q_lo


@settings(max_examples=1500, deadline=None)
@given(states(), actions, st.booleans(), st.booleans())
# regression for docs/ai-audit.md entry 3: killed reduce-only IOC ignored resting sells
@example((1, (OpenOrder(1, Side.SELL, REF + 1, 6), OpenOrder(2, Side.SELL, REF + 1, 15),
              OpenOrder(3, Side.SELL, REF + 1, 15), OpenOrder(4, Side.SELL, REF + 1, 15))),
         [Take(Side.SELL, 1, None)], True, True)
# regression for entry 1: sell headroom must use the no-fill outcome of a buy IOC
@example((-45, ()), [Take(Side.BUY, 10, None), Place(Side.SELL, REF + 2, 15)], False, True)
# async venue: a cancel-and-replace must not free the cancelled size before the venue confirms
@example((20, (OpenOrder(1, Side.BUY, REF - 1, 15), OpenOrder(2, Side.BUY, REF - 2, 15))),
         [CancelAll(), Place(Side.BUY, REF - 1, 20)], False, False)
def test_gate_invariants(state, acts, killed, instant):
    q, orders, *rest = state
    flying = rest[0] if rest else ()
    rm = RiskManager(replace(L, instant_cancels=instant))
    rm.killed = killed
    out = rm.filter(acts, mkview(q, orders, flying), float(REF))
    live, new, takes, ob, os_, q_hi, q_lo = post_state(q, orders, out, flying, instant)

    # I1 worst-case inventory, under every combination of IOC outcomes
    assert q_hi + ob <= L.max_position
    assert q_lo - os_ >= -L.max_position
    # I2 resting orders: post-only, in band, own book never crossed
    for a in new:
        assert a.post_only and abs(a.price - REF) <= L.price_band
    bids = [o.price for o in live.values() if o.side is Side.BUY] + [a.price for a in new if a.side is Side.BUY]
    asks = [o.price for o in live.values() if o.side is Side.SELL] + [a.price for a in new if a.side is Side.SELL]
    if bids and asks:
        assert max(bids) < min(asks)
    # I3 sizes and counts
    for a in new + takes:
        assert 1 <= a.qty <= L.max_order_qty
    for a in takes:
        assert a.limit_price is not None and abs(a.limit_price - REF) <= L.price_band
    assert len(live) + len(new) <= max(L.max_open_orders, len(orders) + len(flying))
    # I4 killed => no new resting orders, IOCs only reduce and never cross through flat
    if killed:
        assert not new
        assert q_lo >= min(q, 0) and q_hi <= max(q, 0)


@settings(max_examples=300, deadline=None)
@given(states(), actions)
def test_malformed_view_only_cancels(state, acts):
    q, orders, _ = state
    assume(orders)
    crossed = MarketView(t=1, bids=((REF + 5, 1),), asks=((REF, 1),), trades=(), my_fills=(),
                         position=q, cash=0, open_orders=orders)
    assert RiskManager(L).filter(acts, crossed, float(REF)) == [CancelAll()]
    assert RiskManager(L).filter(acts, mkview(q, orders), None) == [CancelAll()]

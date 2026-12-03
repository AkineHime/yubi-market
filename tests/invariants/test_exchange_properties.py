"""Property-based tests: random order flow from several owners against the exchange.

After every single operation:
  * book uncrossed, levels sorted and non-empty, FIFO order intact, indexes consistent
  * sum(position) == 0 and sum(cash) + fee_income == 0 (exact integers)
  * audit: no order filled beyond its size, no fill on a cancelled order
At the end, every order is in exactly one terminal state.
"""

from hypothesis import given, settings
from hypothesis import strategies as st

from mm.core.types import Side
from mm.exchange.matching import Exchange, FeeSchedule

owners = st.sampled_from(["a", "b", "c"])
sides = st.sampled_from([Side.BUY, Side.SELL])
prices = st.integers(95, 105)
qtys = st.integers(1, 12)

op = st.one_of(
    st.tuples(st.just("limit"), owners, sides, prices, qtys, st.booleans()),
    st.tuples(st.just("ioc"), owners, sides, st.one_of(st.none(), prices), qtys),
    st.tuples(st.just("cancel"), owners, st.integers(1, 60)),
    st.tuples(st.just("cancel_all"), owners),
)


@settings(max_examples=300, deadline=None)
@given(st.lists(op, max_size=80), st.integers(0, 30), st.integers(0, 30))
def test_random_flow_preserves_invariants(ops, fee, rebate):
    ex = Exchange(FeeSchedule(taker_fee=max(fee, rebate), maker_rebate=rebate), audit=True)
    for o in ops:
        kind = o[0]
        if kind == "limit":
            _, who, side, px, q, po = o
            ex.submit_limit(who, side, px, q, post_only=po)
        elif kind == "ioc":
            _, who, side, lp, q = o
            ex.submit_ioc(who, side, q, lp)
        elif kind == "cancel":
            ex.cancel(o[1], o[2])
        else:
            ex.cancel_all(o[1])
        ex.check_invariants()

    for oid, qty in ex._order_qty.items():
        filled = ex._filled.get(oid, 0)
        resting = ex.book.get(oid)
        cancelled = oid in ex._cancelled
        assert filled <= qty
        if resting is not None:
            assert not cancelled and resting.remaining == qty - filled
        elif not cancelled:
            assert filled == qty, f"order {oid} vanished without being filled or cancelled"


@settings(max_examples=200, deadline=None)
@given(st.lists(st.tuples(sides, prices, qtys), min_size=1, max_size=30), sides, st.integers(1, 200))
def test_sweep_respects_price_time_priority(resting, taker_side, qty):
    ex = Exchange(FeeSchedule(0, 0), audit=True)
    for i, (side, px, q) in enumerate(resting):
        ex.submit_limit(f"m{i}", side, px, q, post_only=True)
    before = [(o.price, o.oid) for o in ex.book._orders.values() if o.side is taker_side.opposite]
    res = ex.submit_ioc("taker", taker_side, qty)
    # fills come out best price first, then oldest first
    keys = [(f.price if taker_side is Side.BUY else -f.price, f.maker_oid) for f in res.fills]
    assert keys == sorted(keys)
    # and only the best-ranked resting orders were touched
    ranked = [oid for _, oid in sorted(before, key=lambda po: (po[0] if taker_side is Side.BUY else -po[0], po[1]))]
    touched = list(dict.fromkeys(f.maker_oid for f in res.fills))  # distinct, in fill order
    assert touched == ranked[: len(touched)]
    # every touched order except possibly the last is fully consumed
    for oid in touched[:-1]:
        assert ex.book.get(oid) is None
    ex.check_invariants()

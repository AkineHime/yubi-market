import pytest

from mm.book.order_book import OrderBook
from mm.core.types import Order, Side


def rest(book, oid, owner, side, price, qty, ts=0):
    book.add_resting(Order(oid, owner, side, price, qty, qty, ts))


def test_empty_book():
    b = OrderBook()
    assert b.best_bid is None and b.best_ask is None
    assert b.depth(Side.BUY, 5) == []
    b.check_invariants()


def test_best_prices_and_depth_ordering():
    b = OrderBook()
    rest(b, 1, "a", Side.BUY, 99, 3)
    rest(b, 2, "a", Side.BUY, 100, 2)
    rest(b, 3, "a", Side.SELL, 103, 4)
    rest(b, 4, "a", Side.SELL, 102, 1)
    assert b.best_bid == 100 and b.best_ask == 102
    assert b.depth(Side.BUY, 5) == [(100, 2), (99, 3)]
    assert b.depth(Side.SELL, 1) == [(102, 1)]
    b.check_invariants()


def test_price_time_priority():
    b = OrderBook()
    rest(b, 1, "m1", Side.SELL, 101, 2)
    rest(b, 2, "m2", Side.SELL, 101, 2)
    rest(b, 3, "m3", Side.SELL, 100, 1)
    res = b.match(Side.BUY, 4, None, ts=1, taker_oid=9, taker_owner="t")
    # better price first (100), then FIFO at 101
    assert [(f.maker, f.price, f.qty) for f in res.fills] == [("m3", 100, 1), ("m1", 101, 2), ("m2", 101, 1)]
    assert res.remaining == 0
    assert b.get(2).remaining == 1 and b.get(1) is None
    b.check_invariants()


def test_limit_price_stops_matching():
    b = OrderBook()
    rest(b, 1, "m", Side.SELL, 101, 5)
    rest(b, 2, "m", Side.SELL, 103, 5)
    res = b.match(Side.BUY, 8, 102, 1, 9, "t")
    assert sum(f.qty for f in res.fills) == 5 and res.remaining == 3
    assert b.best_ask == 103


def test_self_trade_prevention_cancels_resting():
    b = OrderBook()
    rest(b, 1, "me", Side.SELL, 100, 3)
    rest(b, 2, "other", Side.SELL, 100, 3)
    res = b.match(Side.BUY, 3, None, 1, 9, "me")
    assert [o.oid for o in res.stp_cancelled] == [1]
    assert all(f.maker == "other" for f in res.fills)
    assert b.get(1) is None
    b.check_invariants()


def test_cancel_removes_level_and_owner_index():
    b = OrderBook()
    rest(b, 1, "a", Side.BUY, 100, 3)
    assert b.cancel(1).oid == 1
    assert b.cancel(1) is None
    assert b.best_bid is None and b.open_orders("a") == []
    b.check_invariants()


def test_rejects_crossing_and_duplicate_rest():
    b = OrderBook()
    rest(b, 1, "a", Side.SELL, 100, 1)
    with pytest.raises(ValueError):
        rest(b, 2, "a", Side.BUY, 100, 1)
    with pytest.raises(ValueError):
        rest(b, 1, "a", Side.SELL, 101, 1)


def test_invariant_checker_detects_corruption():
    b = OrderBook()
    rest(b, 1, "a", Side.BUY, 100, 3)
    b.get(1).remaining = 0  # corrupt state on purpose
    with pytest.raises(AssertionError):
        b.check_invariants()

import pytest

from mm.core.types import CASH_SCALE, Side
from mm.exchange.matching import Exchange, FeeSchedule


def test_fill_accounting_and_fees():
    ex = Exchange(FeeSchedule(taker_fee=20, maker_rebate=10), audit=True)
    ex.submit_limit("mm", Side.SELL, 100, 5, post_only=True)
    res = ex.submit_ioc("t", Side.BUY, 3)
    assert [(f.price, f.qty) for f in res.fills] == [(100, 3)]
    mm, t = ex.account("mm"), ex.account("t")
    assert mm.position == -3 and t.position == 3
    assert mm.cash == 100 * 3 * CASH_SCALE + 10 * 3
    assert t.cash == -100 * 3 * CASH_SCALE - 20 * 3
    assert ex.fee_income == 10 * 3
    ex.check_invariants()


def test_post_only_rejects_crossing():
    ex = Exchange()
    ex.submit_limit("a", Side.SELL, 100, 1)
    r = ex.submit_limit("b", Side.BUY, 100, 1, post_only=True)
    assert r.reject and r.oid is None
    assert ex.book.best_bid is None


def test_limit_order_matches_then_rests_residual():
    ex = Exchange(audit=True)
    ex.submit_limit("a", Side.SELL, 100, 2)
    r = ex.submit_limit("b", Side.BUY, 101, 5)
    assert sum(f.qty for f in r.fills) == 2 and r.rested
    assert ex.book.best_bid == 101 and ex.book.level_qty(Side.BUY, 101) == 3
    ex.check_invariants()


def test_ioc_never_rests():
    ex = Exchange()
    r = ex.submit_ioc("t", Side.BUY, 5, 100)
    assert not r.rested and not r.fills and len(ex.book) == 0


def test_cannot_cancel_someone_elses_order():
    ex = Exchange()
    oid = ex.submit_limit("a", Side.BUY, 99, 1).oid
    assert not ex.cancel("b", oid)
    assert ex.cancel("a", oid)


@pytest.mark.parametrize("qty,price", [(0, 100), (-1, 100), (1, 0), (1, -5), (10**9, 100)])
def test_bad_orders_rejected(qty, price):
    ex = Exchange()
    assert ex.submit_limit("a", Side.BUY, price, qty).reject


def test_rebate_above_fee_refused():
    with pytest.raises(ValueError):
        Exchange(FeeSchedule(taker_fee=5, maker_rebate=10))

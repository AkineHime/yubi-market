import math

from mm.agent.interface import MarketView, OpenOrder
from mm.agent.market_maker import AdaptiveMarketMaker, external_levels, microprice, reconcile
from mm.core.types import Cancel, CancelAll, Place, Side


def view(**kw):
    d = dict(t=1, bids=((9998, 5),), asks=((10002, 5),), trades=(), my_fills=(), position=0, cash=0,
             open_orders=())
    d.update(kw)
    return MarketView(**d)


def test_external_levels_strip_own_size():
    assert external_levels([(100, 5), (99, 3)], {100: 5, 99: 1}) == [(99, 2)]


def test_microprice_and_spoof_cap():
    assert microprice([(100, 1)], [(102, 1)]) == 101
    spoofed = microprice([(100, 40)], [(102, 2)])
    capped = microprice([(100, 40)], [(102, 2)], size_cap=10)
    assert spoofed > capped > 101  # capping limits how far fake size drags fair value


def test_reconcile_keeps_matching_order():
    oo = (OpenOrder(1, Side.BUY, 99, 5), OpenOrder(2, Side.SELL, 103, 5))
    acts = reconcile(oo, [(Side.BUY, 99, 5), (Side.SELL, 104, 5)], 0.5)
    assert Cancel(1) not in acts and Cancel(2) in acts
    assert Place(Side.SELL, 104, 5) in acts and not any(isinstance(a, Place) and a.side is Side.BUY for a in acts)


def test_reconcile_replaces_mostly_filled_order():
    oo = (OpenOrder(1, Side.BUY, 99, 1),)
    acts = reconcile(oo, [(Side.BUY, 99, 5)], 0.5)
    assert Cancel(1) in acts and Place(Side.BUY, 99, 5) in acts


def test_quotes_both_sides_inside_risk():
    mm = AdaptiveMarketMaker()
    acts = mm.on_event(view())
    places = [a for a in acts if isinstance(a, Place)]
    assert {a.side for a in places} == {Side.BUY, Side.SELL}
    bid = next(a.price for a in places if a.side is Side.BUY)
    ask = next(a.price for a in places if a.side is Side.SELL)
    assert bid < 10_000 < ask and all(a.post_only for a in places)


def test_no_market_data_no_quotes():
    mm = AdaptiveMarketMaker()
    assert mm.on_event(view(bids=(), asks=())) == []


def test_garbage_view_pulls_quotes():
    mm = AdaptiveMarketMaker()
    oo = (OpenOrder(1, Side.BUY, 9990, 5),)
    for bad in (view(bids=((math.nan, 5),), open_orders=oo),
                view(bids=((10005, 5),), asks=((10002, 5),), open_orders=oo),  # crossed
                view(bids=((9998, -3),), open_orders=oo),
                view(position=math.inf, open_orders=oo)):
        assert mm.on_event(bad) == [CancelAll()]


def test_drawdown_leg_trips_while_still_in_profit():
    from mm.agent.risk import RiskLimits, RiskManager

    rm = RiskManager(RiskLimits(max_loss=1e9, max_drawdown=1000))
    rm.update_kill(view(cash=5000 * 100), 10_000)  # P&L +5000 -> new peak
    assert not rm.killed
    rm.update_kill(view(cash=4500 * 100), 10_000)  # gave back 500
    assert not rm.killed
    rm.update_kill(view(cash=3900 * 100), 10_000)  # gave back 1100, still +3900 overall
    assert rm.killed and "drawdown" in rm.kill_reason


def test_kill_switch_cancels_and_only_reduces():
    mm = AdaptiveMarketMaker()
    # long 30 lots bought at 10,200 while the market is at 10,000: loss = 6,000 > 2,500 limit
    v = view(position=30, cash=-30 * 10_200 * 100)
    acts = mm.on_event(v)
    assert mm.risk.killed
    assert acts[0] == CancelAll()
    assert not any(isinstance(a, Place) for a in acts)
    takes = [a for a in acts[1:]]
    assert takes and all(a.side is Side.SELL and a.qty <= 30 for a in takes)
    # stays killed even when the loss recovers
    assert not any(isinstance(a, Place) for a in mm.on_event(view(position=0, cash=0)))


def test_one_sided_book_keeps_fair_below_visible_asks():
    # Only asks visible: whatever fair the agent carried, it must not sit at or above them,
    # or its own bid would be priced off a value the market is already offering below.
    from mm.agent.market_maker import MMConfig

    for cfg in (MMConfig(), MMConfig(one_sided_fair=False)):
        mm = AdaptiveMarketMaker(config=cfg)
        mm.on_event(view(t=1, bids=((10_048, 5),), asks=((10_052, 5),)))
        mm.on_event(view(t=2, bids=(), asks=((10_010, 5),)))
        if cfg.one_sided_fair:
            assert mm.fair < 10_010
        else:
            assert mm.fair >= 10_010  # the old behaviour this flag fixes


def test_naive_baseline_is_textbook():
    from mm.agent.baselines import naive_as

    c = naive_as().cfg
    assert not c.use_toxicity and not c.learn_fill_rate and not c.one_sided_fair and c.stale_widen == 0.1

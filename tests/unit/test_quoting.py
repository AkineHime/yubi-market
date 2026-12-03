import math

import pytest

from mm.agent.quoting import QuoteParams, as_half_spread, compute_quotes, reservation_price

P = QuoteParams(min_half_spread=0.0, max_half_spread=1e9)


def test_reservation_price_closed_form():
    # r = s - q * gamma * sigma^2 * tau
    assert reservation_price(100.0, 10, 2.0, P) == pytest.approx(100 - 10 * P.gamma * 4 * P.tau)
    assert reservation_price(100.0, 0, 2.0, P) == 100.0


def test_half_spread_closed_form():
    s = 1.5
    total = P.gamma * s * s * P.tau + (2 / P.gamma) * math.log(1 + P.gamma / P.k)
    assert as_half_spread(s, P) == pytest.approx(total / 2)


def quote(**kw):
    base = dict(fair=10_000.0, sigma=1.0, q=0, inv_limit=50, toxicity=0.0, imbalance=0.0,
                jump_active=False, p=QuoteParams())
    base.update(kw)
    return compute_quotes(**base)


def test_symmetric_when_flat():
    d = quote()
    assert d.bid_px < 10_000 < d.ask_px
    assert 10_000 - d.bid_px == d.ask_px - 10_000
    assert d.bid_qty == d.ask_qty == QuoteParams().base_size


def test_long_inventory_skews_down_and_shrinks_bid():
    flat, long_ = quote(), quote(q=40, sigma=2.0)
    assert long_.reservation < flat.reservation
    assert long_.bid_qty < long_.ask_qty


def test_at_limit_no_bid():
    assert quote(q=50).bid_px is None
    assert quote(q=-50).ask_px is None


def test_toxicity_widens_and_shrinks():
    calm, toxic = quote(), quote(toxicity=1.0)
    assert toxic.half_spread > calm.half_spread
    assert toxic.bid_qty < calm.bid_qty


def test_buy_pressure_shifts_up_and_widens_ask():
    d = quote(imbalance=1.0, sigma=2.0)
    flat = quote(sigma=2.0)
    assert d.reservation > flat.reservation
    assert (d.ask_px - d.reservation) > (d.reservation - d.bid_px)


def test_jump_cooldown_widens():
    assert quote(jump_active=True).half_spread > quote().half_spread


def test_baseline_mode_ignores_toxicity():
    a = quote(toxicity=1.0, imbalance=1.0, jump_active=True, use_toxicity=False)
    b = quote(use_toxicity=False)
    assert (a.bid_px, a.ask_px) == (b.bid_px, b.ask_px)


@pytest.mark.parametrize("q", range(-50, 51, 7))
@pytest.mark.parametrize("tox", [0.0, 0.5, 1.0])
def test_never_inverted(q, tox):
    d = quote(q=q, toxicity=tox, sigma=3.0)
    if d.bid_px is not None and d.ask_px is not None:
        assert d.bid_px < d.ask_px


def test_glft_closed_form_properties():
    from mm.agent.quoting import glft

    w, half = glft(0, 1.0, 0.01, 1.0, 0.5)
    assert w > 0 and half == pytest.approx(math.log1p(0.01) / 0.01 + w / 2)
    assert glft(0, 2.0, 0.01, 1.0, 0.5)[0] == pytest.approx(2 * w)  # skew scales with sigma
    assert glft(0, 1.0, 0.01, 1.0, 2.0)[0] < w  # busier market => less skew needed


def test_glft_mode_skews_against_inventory():
    p = QuoteParams(model="glft")
    flat, long_, short = quote(p=p), quote(p=p, q=20), quote(p=p, q=-20)
    assert short.reservation > flat.reservation > long_.reservation
    assert long_.bid_px <= flat.bid_px and short.ask_px >= flat.ask_px


def test_learned_k_overrides_spread():
    wide, tight = quote(k=0.2), quote(k=3.0)
    assert wide.ask_px - wide.bid_px > tight.ask_px - tight.bid_px

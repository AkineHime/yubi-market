"""Quote construction: Avellaneda-Stoikov (2008) with toxicity-aware extensions.

Avellaneda-Stoikov, with mid s, inventory q, risk aversion gamma, volatility sigma,
horizon tau and order-arrival decay k (fill intensity  lambda(delta) = A * exp(-k * delta)):

    reservation price   r     = s - q * gamma * sigma^2 * tau
    optimal total spread       = gamma * sigma^2 * tau + (2 / gamma) * ln(1 + gamma / k)

We use a *rolling* horizon (tau constant) because there is no end-of-day in a
continuous market, and add three extensions:

  1. toxicity widening:  half_spread *= 1 + tox_widen * toxicity      (toxicity in [0, 1])
  2. directional flow:   fair value shifts by imb_skew * imbalance * sigma, and the side
                         facing aggressive flow is widened further
  3. jump cooldown:      half_spread *= jump_mult while a jump is being digested

Sizes shrink on the side that would grow inventory, and with toxicity.
All maths here is in ticks (floats); conversion to integer prices happens last.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class QuoteParams:
    # defaults chosen by `mm calibrate` on TRAIN seeds 0-2 (plateau centre, see docs/DEFENSE.md)
    gamma: float = 0.005  # risk aversion (per tick^2 * lot)
    k: float = 1.0  # order-arrival decay (1/ticks)
    tau: float = 30.0  # rolling horizon (steps)
    min_half_spread: float = 2.0  # ticks
    max_half_spread: float = 25.0  # ticks
    tox_widen: float = 1.0
    imb_skew: float = 0.25  # fair-value shift per unit imbalance, in sigmas
    side_widen: float = 0.5  # extra widening (in sigmas) on the side facing one-way flow
    jump_mult: float = 2.0
    base_size: int = 5
    tox_size_cut: float = 0.7  # at toxicity 1, size is cut by 70%
    model: str = "as"  # "as" (Avellaneda-Stoikov, rolling tau) or "glft" (infinite horizon)
    arrival_a: float = 0.3  # GLFT fill intensity at the fair price (per step), if not learned


@dataclass(frozen=True, slots=True)
class QuoteDecision:
    bid_px: int | None
    bid_qty: int
    ask_px: int | None
    ask_qty: int
    reservation: float
    half_spread: float


def reservation_price(fair: float, q: int, sigma: float, p: QuoteParams) -> float:
    return fair - q * p.gamma * sigma * sigma * p.tau


def as_half_spread(sigma: float, p: QuoteParams, k: float | None = None) -> float:
    total = p.gamma * sigma * sigma * p.tau + (2.0 / p.gamma) * math.log1p(p.gamma / (k if k is not None else p.k))
    return total / 2.0


def glft(q: int, sigma: float, gamma: float, k: float, a: float) -> tuple[float, float]:
    """Gueant-Lehalle-Fernandez-Tapia (2013) closed-form approximation for a market with
    no closing time and bounded inventory:

        delta_bid(q) ~ (1/g) ln(1 + g/k) + (2q + 1)/2 * w
        delta_ask(q) ~ (1/g) ln(1 + g/k) - (2q - 1)/2 * w
        w = sqrt( sigma^2 g / (2 k A) * (1 + g/k)^(1 + k/g) )

    which is a reservation-price shift of -q*w and a half-spread of base + w/2.
    Returns (inventory skew per lot w, half-spread)."""
    base = math.log1p(gamma / k) / gamma
    w = math.sqrt(sigma * sigma * gamma / (2.0 * k * a) * math.exp((1.0 + k / gamma) * math.log1p(gamma / k)))
    return w, base + w / 2.0


def compute_quotes(
    fair: float,
    sigma: float,
    q: int,
    inv_limit: int,
    toxicity: float,
    imbalance: float,
    jump_active: bool,
    p: QuoteParams,
    use_toxicity: bool = True,
    k: float | None = None,
    arrival_a: float | None = None,
) -> QuoteDecision:
    """``k`` / ``arrival_a`` override the fixed parameters with learned ones."""
    tox = min(1.0, max(0.0, toxicity)) if use_toxicity else 0.0
    imb = max(-1.0, min(1.0, imbalance)) if use_toxicity else 0.0

    fair_adj = fair + p.imb_skew * imb * sigma
    kk = k if k is not None else p.k
    if p.model == "glft":
        w, base_half = glft(q, sigma, p.gamma, kk, arrival_a if arrival_a is not None else p.arrival_a)
        r = fair_adj - q * w
    else:
        r = reservation_price(fair_adj, q, sigma, p)
        base_half = as_half_spread(sigma, p, kk)

    half = base_half * (1.0 + p.tox_widen * tox)
    if jump_active and use_toxicity:
        half *= p.jump_mult
    half = min(p.max_half_spread, max(p.min_half_spread, half))
    bid_half = half + p.side_widen * sigma * max(0.0, -imb)  # aggressive sellers hit bids
    ask_half = half + p.side_widen * sigma * max(0.0, imb)  # aggressive buyers lift asks

    bid_px = math.floor(r - bid_half)
    ask_px = math.ceil(r + ask_half)
    if ask_px <= bid_px:  # rounding can only collapse, never invert, but stay safe
        ask_px = bid_px + 1

    size = p.base_size * (1.0 - p.tox_size_cut * tox)
    lim = max(1, inv_limit)
    bid_qty = int(round(size * min(1.0, max(0.0, 1.0 - q / lim))))
    ask_qty = int(round(size * min(1.0, max(0.0, 1.0 + q / lim))))
    return QuoteDecision(
        bid_px=bid_px if bid_qty > 0 and bid_px > 0 else None,
        bid_qty=bid_qty,
        ask_px=ask_px if ask_qty > 0 else None,
        ask_qty=ask_qty,
        reservation=r,
        half_spread=half,
    )

"""Exchange: order entry, matching, per-participant accounts and fees.

Accounting is exact integer arithmetic in cash units (CASH_SCALE per tick*lot):
  buyer.cash  -= price * qty * CASH_SCALE ; buyer.position  += qty
  seller.cash += price * qty * CASH_SCALE ; seller.position -= qty
  taker pays taker_fee per lot, maker receives maker_rebate per lot, exchange keeps the difference.

Conservation invariants (checked by ``check_invariants``):
  sum(position) == 0
  sum(cash) + fee_income == 0
With ``audit=True`` the exchange also records per-order fill totals and proves
no order is ever filled beyond its quantity, or after it was cancelled.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from mm.book.order_book import OrderBook
from mm.core.types import CASH_SCALE, Fill, Order, Side


@dataclass(slots=True)
class Account:
    cash: int = 0  # cash units
    position: int = 0  # lots
    volume: int = 0  # lots traded
    fees_paid: int = 0  # net fees in cash units (negative = net rebate earned)

    def mark(self, price: float) -> float:
        """Mark-to-market value in ticks*lots."""
        return self.cash / CASH_SCALE + self.position * price


class ExchangeError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class SubmitResult:
    oid: int | None
    fills: tuple[Fill, ...]
    rested: bool
    reject: str | None = None


@dataclass(slots=True)
class FeeSchedule:
    taker_fee: int = 20  # cash units per lot  (0.20 tick)
    maker_rebate: int = 10  # cash units per lot  (0.10 tick)


class Exchange:
    def __init__(
        self,
        fees: FeeSchedule | None = None,
        max_order_qty: int = 1_000,
        audit: bool = False,
    ) -> None:
        self.book = OrderBook()
        self.fees = fees or FeeSchedule()
        if self.fees.maker_rebate > self.fees.taker_fee:
            raise ValueError("maker rebate above taker fee would let the exchange mint cash")
        self.max_order_qty = max_order_qty
        self.accounts: dict[str, Account] = {}
        self.fee_income = 0
        self.ts = 0
        self._next_oid = 1
        self.tape: list[Fill] = []
        self.audit = audit
        self._order_qty: dict[int, int] = {}
        self._filled: dict[int, int] = {}
        self._cancelled: set[int] = set()

    # -------------------------------------------------------------- accounts
    def account(self, owner: str) -> Account:
        acct = self.accounts.get(owner)
        if acct is None:
            acct = self.accounts[owner] = Account()
        return acct

    # ---------------------------------------------------------------- orders
    def _new_oid(self) -> int:
        oid = self._next_oid
        self._next_oid += 1
        return oid

    def _validate(self, side: Side, qty: int, price: int | None) -> str | None:
        if not isinstance(side, Side):
            return "bad side"
        if not isinstance(qty, int) or qty <= 0:
            return "qty must be a positive integer"
        if qty > self.max_order_qty:
            return "qty above exchange max"
        if price is not None and (not isinstance(price, int) or price <= 0):
            return "price must be a positive integer"
        return None

    def submit_limit(
        self, owner: str, side: Side, price: int, qty: int, post_only: bool = False
    ) -> SubmitResult:
        reject = self._validate(side, qty, price)
        if reject:
            return SubmitResult(None, (), False, reject)
        if post_only and self.book.would_cross(side, price):
            return SubmitResult(None, (), False, "post-only would cross")
        oid = self._new_oid()
        if self.audit:
            self._order_qty[oid] = qty
        res = self.book.match(side, qty, price, self.ts, oid, owner)
        self._on_stp(res.stp_cancelled)
        self._apply_fills(res.fills)
        rested = False
        if res.remaining > 0:
            self.book.add_resting(Order(oid, owner, side, price, qty, res.remaining, self.ts))
            rested = True
        return SubmitResult(oid, tuple(res.fills), rested)

    def submit_ioc(
        self, owner: str, side: Side, qty: int, limit_price: int | None = None
    ) -> SubmitResult:
        reject = self._validate(side, qty, limit_price)
        if reject:
            return SubmitResult(None, (), False, reject)
        oid = self._new_oid()
        if self.audit:
            self._order_qty[oid] = qty
        res = self.book.match(side, qty, limit_price, self.ts, oid, owner)
        self._on_stp(res.stp_cancelled)
        self._apply_fills(res.fills)
        if self.audit and res.remaining > 0:
            self._cancelled.add(oid)  # IOC residual is cancelled, never rests
        return SubmitResult(oid, tuple(res.fills), False)

    def cancel(self, owner: str, oid: int) -> bool:
        order = self.book.get(oid)
        if order is None or order.owner != owner:
            return False
        self.book.cancel(oid)
        if self.audit:
            self._cancelled.add(oid)
        return True

    def cancel_all(self, owner: str) -> int:
        n = 0
        for o in self.book.open_orders(owner):
            n += self.cancel(owner, o.oid)
        return n

    # --------------------------------------------------------------- internals
    def _on_stp(self, cancelled: list[Order]) -> None:
        if self.audit:
            self._cancelled.update(o.oid for o in cancelled)

    def _apply_fills(self, fills: list[Fill]) -> None:
        tf, mr = self.fees.taker_fee, self.fees.maker_rebate
        for f in fills:
            notional = f.price * f.qty * CASH_SCALE
            if f.aggressor is Side.BUY:
                buyer, seller = self.account(f.taker), self.account(f.maker)
            else:
                buyer, seller = self.account(f.maker), self.account(f.taker)
            buyer.cash -= notional
            buyer.position += f.qty
            seller.cash += notional
            seller.position -= f.qty
            buyer.volume += f.qty
            seller.volume += f.qty
            taker, maker = self.account(f.taker), self.account(f.maker)
            taker.cash -= tf * f.qty
            taker.fees_paid += tf * f.qty
            maker.cash += mr * f.qty
            maker.fees_paid -= mr * f.qty
            self.fee_income += (tf - mr) * f.qty
            if self.audit:
                for oid in (f.maker_oid, f.taker_oid):
                    if oid in self._cancelled:
                        raise ExchangeError(f"fill on cancelled order {oid}")
                    self._filled[oid] = self._filled.get(oid, 0) + f.qty
                    if self._filled[oid] > self._order_qty[oid]:
                        raise ExchangeError(f"double fill: order {oid} overfilled")
            self.tape.append(f)

    def check_invariants(self) -> None:
        self.book.check_invariants()
        pos = sum(a.position for a in self.accounts.values())
        if pos != 0:
            raise ExchangeError(f"position not conserved: {pos}")
        cash = sum(a.cash for a in self.accounts.values())
        if cash + self.fee_income != 0:
            raise ExchangeError(f"cash not conserved: {cash} + {self.fee_income}")

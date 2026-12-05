"""Bond cash-flow schedule generation and accrued interest calculation.

Conventions:
- Supports annual (1), semi-annual (2), quarterly (4), and zero-coupon (0) bonds.
- Unadjusted accrual period dates follow backward stepping from maturity with EOM rule.
- Payment dates apply the stated business-day adjustment (default: NONE/unadjusted)
  without altering fixed-rate accrual boundaries (standard bond convention).
- First-period stubs (when issue_date is off-schedule) are prorated by day-count ratio.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import lru_cache

from valuation.daycount import (
    DayCountConvention,
    add_months,
    adjust_business_day,
    normalize_day_count,
    year_fraction,
)


@dataclass(frozen=True)
class CashFlow:
    """Single scheduled bond cash flow."""

    accrual_start: date
    accrual_end: date
    payment_date: date
    coupon_amount: float
    principal_amount: float
    is_stub: bool = False

    @property
    def total_amount(self) -> float:
        return self.coupon_amount + self.principal_amount


def _validate_schedule_inputs(
    issue_date: date,
    maturity_date: date,
    coupon_rate: float,
    frequency: int,
    face_value: float,
) -> None:
    if maturity_date <= issue_date:
        raise ValueError(f"maturity_date ({maturity_date}) must be strictly after issue_date ({issue_date}).")
    if coupon_rate < 0.0:
        raise ValueError(f"coupon_rate must be non-negative, got {coupon_rate}.")
    if frequency not in (0, 1, 2, 4):
        raise ValueError(f"frequency must be in (0, 1, 2, 4), got {frequency}.")
    if face_value <= 0.0:
        raise ValueError(f"face_value must be positive, got {face_value}.")


def _build_schedule(
    issue_date: date,
    maturity_date: date,
    coupon_rate: float,
    frequency: int,
    conv: DayCountConvention,
    face_value: float,
    eom: bool,
    business_day_convention: str,
    holidays: set[date] | None,
) -> tuple[CashFlow, ...]:
    if frequency == 0:
        pay_dt = adjust_business_day(maturity_date, business_day_convention, holidays)
        return (
            CashFlow(
                accrual_start=issue_date,
                accrual_end=maturity_date,
                payment_date=pay_dt,
                coupon_amount=0.0,
                principal_amount=float(face_value),
                is_stub=False,
            ),
        )

    step_months = 12 // frequency
    unadjusted_dates: list[date] = [maturity_date]
    k = 1
    while True:
        prev_dt = add_months(maturity_date, -k * step_months, eom=eom)
        if prev_dt <= issue_date:
            break
        unadjusted_dates.append(prev_dt)
        k += 1

    first_regular_prev = add_months(maturity_date, -k * step_months, eom=eom)
    has_stub = first_regular_prev != issue_date
    unadjusted_dates.append(issue_date)
    unadjusted_dates.reverse()

    schedule: list[CashFlow] = []
    n_periods = len(unadjusted_dates) - 1
    for idx in range(n_periods):
        p_start = unadjusted_dates[idx]
        p_end = unadjusted_dates[idx + 1]
        is_stub = idx == 0 and has_stub

        if coupon_rate == 0.0:
            cpn = 0.0
        elif is_stub:
            stub_yf = year_fraction(
                p_start, p_end, conv, frequency=frequency, ref_start=first_regular_prev, ref_end=p_end
            )
            reg_yf = year_fraction(
                first_regular_prev, p_end, conv, frequency=frequency, ref_start=first_regular_prev, ref_end=p_end
            )
            ratio = stub_yf / reg_yf if reg_yf > 0.0 else 0.0
            cpn = face_value * (coupon_rate / frequency) * ratio
        else:
            cpn = face_value * (coupon_rate / frequency)

        principal = float(face_value) if idx == n_periods - 1 else 0.0
        pay_dt = adjust_business_day(p_end, business_day_convention, holidays)
        schedule.append(
            CashFlow(
                accrual_start=p_start,
                accrual_end=p_end,
                payment_date=pay_dt,
                coupon_amount=cpn,
                principal_amount=principal,
                is_stub=is_stub,
            )
        )
    return tuple(schedule)


@lru_cache(maxsize=2048)
def _generate_schedule_cached(
    issue_date: date,
    maturity_date: date,
    coupon_rate: float,
    frequency: int,
    conv: DayCountConvention,
    face_value: float,
    eom: bool,
    business_day_convention: str,
) -> tuple[CashFlow, ...]:
    return _build_schedule(
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_rate=coupon_rate,
        frequency=frequency,
        conv=conv,
        face_value=face_value,
        eom=eom,
        business_day_convention=business_day_convention,
        holidays=None,
    )


def generate_schedule(
    issue_date: date,
    maturity_date: date,
    coupon_rate: float,
    frequency: int = 2,
    day_count: str | DayCountConvention = DayCountConvention.THIRTY_360_US,
    face_value: float = 100.0,
    eom: bool = True,
    business_day_convention: str = "NONE",
    holidays: set[date] | None = None,
) -> list[CashFlow]:
    """Generate the full cash-flow schedule from issue_date to maturity_date."""
    _validate_schedule_inputs(issue_date, maturity_date, coupon_rate, frequency, face_value)
    conv = normalize_day_count(day_count)

    if holidays is None:
        return list(
            _generate_schedule_cached(
                issue_date=issue_date,
                maturity_date=maturity_date,
                coupon_rate=float(coupon_rate),
                frequency=frequency,
                conv=conv,
                face_value=float(face_value),
                eom=eom,
                business_day_convention=business_day_convention,
            )
        )
    return list(
        _build_schedule(
            issue_date=issue_date,
            maturity_date=maturity_date,
            coupon_rate=float(coupon_rate),
            frequency=frequency,
            conv=conv,
            face_value=float(face_value),
            eom=eom,
            business_day_convention=business_day_convention,
            holidays=holidays,
        )
    )


def accrued_interest(
    settlement_date: date,
    issue_date: date,
    maturity_date: date,
    coupon_rate: float,
    frequency: int = 2,
    day_count: str | DayCountConvention = DayCountConvention.THIRTY_360_US,
    face_value: float = 100.0,
    eom: bool = True,
    business_day_convention: str = "NONE",
    holidays: set[date] | None = None,
) -> float:
    """Compute accrued interest on `settlement_date` (returns 0.0 at/after maturity or before issue)."""
    _validate_schedule_inputs(issue_date, maturity_date, coupon_rate, frequency, face_value)
    if frequency == 0 or coupon_rate == 0.0:
        return 0.0
    if settlement_date <= issue_date or settlement_date >= maturity_date:
        return 0.0

    conv = normalize_day_count(day_count)
    schedule = generate_schedule(
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_rate=coupon_rate,
        frequency=frequency,
        day_count=conv,
        face_value=face_value,
        eom=eom,
        business_day_convention=business_day_convention,
        holidays=holidays,
    )

    step_months = 12 // frequency
    for cf in schedule:
        if cf.accrual_start <= settlement_date < cf.accrual_end:
            ref_start = add_months(cf.accrual_end, -step_months, eom=eom) if cf.is_stub else cf.accrual_start
            ref_end = cf.accrual_end
            if cf.is_stub:
                accrual_yf = year_fraction(
                    cf.accrual_start, settlement_date, conv, frequency=frequency, ref_start=ref_start, ref_end=ref_end
                )
                period_yf = year_fraction(
                    cf.accrual_start, cf.accrual_end, conv, frequency=frequency, ref_start=ref_start, ref_end=ref_end
                )
                return cf.coupon_amount * (accrual_yf / period_yf) if period_yf > 0.0 else 0.0
            yf = year_fraction(
                cf.accrual_start, settlement_date, conv, frequency=frequency, ref_start=ref_start, ref_end=ref_end
            )
            full_yf = year_fraction(
                cf.accrual_start, cf.accrual_end, conv, frequency=frequency, ref_start=ref_start, ref_end=ref_end
            )
            return cf.coupon_amount * (yf / full_yf) if full_yf > 0.0 else 0.0

    return 0.0


def future_cashflows(
    settlement_date: date,
    issue_date: date,
    maturity_date: date,
    coupon_rate: float,
    frequency: int = 2,
    day_count: str | DayCountConvention = DayCountConvention.THIRTY_360_US,
    face_value: float = 100.0,
    eom: bool = True,
    business_day_convention: str = "NONE",
    holidays: set[date] | None = None,
) -> list[CashFlow]:
    """Return cash flows with payment_date strictly after `settlement_date`."""
    schedule = generate_schedule(
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_rate=coupon_rate,
        frequency=frequency,
        day_count=day_count,
        face_value=face_value,
        eom=eom,
        business_day_convention=business_day_convention,
        holidays=holidays,
    )
    return [cf for cf in schedule if cf.payment_date > settlement_date]

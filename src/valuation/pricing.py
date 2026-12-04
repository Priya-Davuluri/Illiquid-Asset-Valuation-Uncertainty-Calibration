"""Deterministic bond pricing over a zero curve and Brent spread solver.

Pricing equation (Section 7.1):
    P_dirty(s) = sum_i CF_i * (1 + (z(t_i) + s) / f)^(-f * t_i)

For zero-coupon bonds (frequency == 0), semi-annual bond-equivalent compounding (f = 2)
is used so discounting matches corporate/sovereign bond conventions.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
from scipy.optimize import brentq

from valuation.cashflows import accrued_interest, future_cashflows
from valuation.curve import NelsonSiegelCurve
from valuation.daycount import DayCountConvention, normalize_day_count, year_fraction


class PricingDomainError(ValueError):
    """Raised when pricing inputs violate domain bounds (e.g., matured bond, invalid compounding)."""


class UnsupportedInstrumentError(ValueError):
    """Raised when an instrument cannot be safely priced (e.g., callable without call terms)."""


class SpreadSolveError(ValueError):
    """Raised when Brent root-finding cannot solve a spread for the given price."""


@dataclass(frozen=True)
class BondTerms:
    """Term-sheet parameters required for deterministic bond cash-flow pricing."""

    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: float
    frequency: int = 2
    day_count: str | DayCountConvention = DayCountConvention.THIRTY_360_US
    face_value: float = 100.0
    eom: bool = True
    business_day_convention: str = "NONE"
    is_callable: bool = False
    call_date: date | None = None
    call_price: float | None = None


@dataclass(frozen=True)
class PricedBondResult:
    """Output of deterministic bond pricing."""

    dirty_price: float
    clean_price: float
    accrued_interest: float
    spread: float
    warning_flags: tuple[str, ...] = ()


def _compounding_frequency(frequency: int) -> int:
    return 2 if frequency == 0 else frequency


def _future_cf_vectors(
    bond: BondTerms,
    settlement_date: date,
    maturity_override: date | None = None,
    redemption_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    eff_maturity = maturity_override if maturity_override is not None else bond.maturity_date
    if eff_maturity <= settlement_date:
        raise PricingDomainError(
            f"Bond {bond.bond_id} matures on/before settlement_date ({eff_maturity} <= {settlement_date})."
        )

    conv = normalize_day_count(bond.day_count)
    cfs = future_cashflows(
        settlement_date=settlement_date,
        issue_date=bond.issue_date,
        maturity_date=eff_maturity,
        coupon_rate=bond.coupon_rate,
        frequency=bond.frequency,
        day_count=conv,
        face_value=bond.face_value,
        eom=bond.eom,
        business_day_convention=bond.business_day_convention,
    )
    if not cfs:
        raise PricingDomainError(f"Bond {bond.bond_id} has no future cash flows after {settlement_date}.")

    times: list[float] = []
    amounts: list[float] = []
    for idx, cf in enumerate(cfs):
        # Year fraction from settlement_date to cash flow date using bond day count.
        t_i = year_fraction(settlement_date, cf.payment_date, conv, frequency=_compounding_frequency(bond.frequency))
        if t_i <= 0.0:
            continue
        amt = cf.total_amount
        if idx == len(cfs) - 1 and redemption_override is not None:
            amt = cf.coupon_amount + redemption_override
        times.append(t_i)
        amounts.append(amt)

    if not times:
        raise PricingDomainError(f"Bond {bond.bond_id} has no cash flows with positive time to payment.")

    accrued = accrued_interest(
        settlement_date=settlement_date,
        issue_date=bond.issue_date,
        maturity_date=eff_maturity,
        coupon_rate=bond.coupon_rate,
        frequency=bond.frequency,
        day_count=conv,
        face_value=bond.face_value,
        eom=bond.eom,
        business_day_convention=bond.business_day_convention,
    )
    return np.asarray(times, dtype=float), np.asarray(amounts, dtype=float), float(accrued)


def _pv_from_vectors(
    times: np.ndarray,
    amounts: np.ndarray,
    zero_rates: np.ndarray,
    spread: float,
    comp_freq: int,
) -> float:
    if not np.isfinite(spread):
        raise PricingDomainError(f"spread must be finite, got {spread}.")
    bases = 1.0 + (zero_rates + spread) / comp_freq
    if np.any(bases <= 0.0):
        raise PricingDomainError(
            f"Non-positive compounding base encountered at spread={spread:.6f}: min base={float(np.min(bases)):.6f}."
        )
    dfs = np.power(bases, -comp_freq * times)
    pv = float(np.dot(amounts, dfs))
    if not np.isfinite(pv):
        raise PricingDomainError(f"Non-finite present value at spread={spread:.6f}.")
    return pv


def price_bond(
    bond: BondTerms,
    settlement_date: date,
    curve: NelsonSiegelCurve,
    spread: float,
) -> PricedBondResult:
    """Price a bond at `settlement_date` given a zero curve and spread (in decimal)."""
    if bond.is_callable:
        if bond.call_date is None or bond.call_price is None:
            raise UnsupportedInstrumentError(
                f"Bond {bond.bond_id} is callable without call_date/call_price; cannot safely ignore call feature."
            )
    comp_freq = _compounding_frequency(bond.frequency)
    times, amounts, accrued = _future_cf_vectors(bond, settlement_date)
    z_mat = np.asarray(curve.zero_rate(times), dtype=float)
    dirty_mat = _pv_from_vectors(times, amounts, z_mat, spread, comp_freq)
    clean_mat = dirty_mat - accrued

    if bond.is_callable and bond.call_date is not None and bond.call_price is not None:
        if bond.call_date > settlement_date and bond.call_date < bond.maturity_date:
            c_times, c_amounts, c_accrued = _future_cf_vectors(
                bond,
                settlement_date,
                maturity_override=bond.call_date,
                redemption_override=bond.call_price,
            )
            z_call = np.asarray(curve.zero_rate(c_times), dtype=float)
            dirty_call = _pv_from_vectors(c_times, c_amounts, z_call, spread, comp_freq)
            clean_call = dirty_call - c_accrued
            if dirty_call < dirty_mat:
                return PricedBondResult(
                    dirty_price=dirty_call,
                    clean_price=clean_call,
                    accrued_interest=c_accrued,
                    spread=spread,
                    warning_flags=("CALLABLE_PRICED_TO_WORST",),
                )
        return PricedBondResult(
            dirty_price=dirty_mat,
            clean_price=clean_mat,
            accrued_interest=accrued,
            spread=spread,
            warning_flags=("CALLABLE_PRICED_TO_WORST",),
        )

    return PricedBondResult(
        dirty_price=dirty_mat,
        clean_price=clean_mat,
        accrued_interest=accrued,
        spread=spread,
        warning_flags=(),
    )


def solve_spread_from_price(
    bond: BondTerms,
    settlement_date: date,
    curve: NelsonSiegelCurve,
    target_price: float,
    price_type: str = "dirty",
    xtol: float = 1e-10,
) -> float:
    """Solve credit spread (decimal) from clean or dirty price using Brent's method."""
    if not np.isfinite(target_price) or target_price <= 0.0:
        raise SpreadSolveError(f"target_price must be positive and finite, got {target_price}.")
    if bond.is_callable:
        if bond.call_date is None or bond.call_price is None:
            raise UnsupportedInstrumentError(
                f"Bond {bond.bond_id} is callable without call_date/call_price; spread inversion unsupported."
            )

    comp_freq = _compounding_frequency(bond.frequency)
    times, amounts, accrued = _future_cf_vectors(bond, settlement_date)
    z_vec = np.asarray(curve.zero_rate(times), dtype=float)

    ptype = price_type.strip().lower()
    if ptype not in ("dirty", "clean"):
        raise ValueError(f"price_type must be 'dirty' or 'clean', got {price_type!r}.")

    if bond.is_callable:
        if ptype == "dirty":
            def objective(s: float) -> float:
                return price_bond(bond, settlement_date, curve, s).dirty_price - float(target_price)
        else:
            def objective(s: float) -> float:
                return price_bond(bond, settlement_date, curve, s).clean_price - float(target_price)
        target_label = f"{ptype} price {float(target_price):.4f}"
    else:
        target_dirty = float(target_price) if ptype == "dirty" else float(target_price) + accrued
        if target_dirty <= 0.0:
            raise SpreadSolveError(f"Implied dirty price must be positive, got {target_dirty}.")

        def objective(s: float) -> float:
            return _pv_from_vectors(times, amounts, z_vec, s, comp_freq) - target_dirty

        target_label = f"dirty price {target_dirty:.4f}"

    # Lowest spread where all compounding bases 1 + (z_i + s)/f remain strictly positive.
    min_valid_s = float(-comp_freq * np.min(1.0 + z_vec / comp_freq) + 1e-5)
    s_low = max(min_valid_s, -0.45)

    f_low = objective(s_low)
    if f_low < 0.0:
        raise SpreadSolveError(
            f"Target {target_label} exceeds maximum feasible PV "
            f"{float(target_price) + f_low:.4f} at lower spread bound {s_low:.4f}."
        )

    s_high = 0.50
    f_high = objective(s_high)
    while f_high > 0.0 and s_high < 5.0:
        s_high *= 2.0
        f_high = objective(s_high)

    if f_high > 0.0:
        raise SpreadSolveError(
            f"Target {target_label} is below PV {float(target_price) + f_high:.4f} "
            f"even at extreme spread {s_high:.2f}."
        )

    return float(brentq(objective, s_low, s_high, xtol=xtol, maxiter=200))

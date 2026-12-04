"""Edge-case tests for fixed-income day counts, schedules, curves, and pricing."""

from __future__ import annotations

from datetime import date

import pytest

from valuation.cashflows import accrued_interest, future_cashflows
from valuation.curve import NelsonSiegelCurve, fit_nelson_siegel
from valuation.daycount import year_fraction
from valuation.pricing import BondTerms, PricingDomainError, SpreadSolveError, price_bond, solve_spread_from_price


def test_leap_day_and_end_of_month() -> None:
    assert year_fraction(date(2024, 2, 29), date(2025, 2, 28), "30/360 US") == pytest.approx(1.0)
    assert year_fraction(date(2024, 2, 29), date(2025, 2, 28), "ACT/365F") == pytest.approx(365.0 / 365.0)
    assert year_fraction(date(2024, 2, 28), date(2024, 2, 29), "ACT/360") == pytest.approx(1.0 / 360.0)


def test_maturity_today_or_in_the_past_rejected_for_pricing() -> None:
    curve = NelsonSiegelCurve(beta0=0.04, beta1=-0.01, beta2=0.0, tau=2.0)
    bond = BondTerms(
        bond_id="MATURED",
        issue_date=date(2020, 1, 15),
        maturity_date=date(2025, 1, 15),
        coupon_rate=0.05,
    )
    # Maturity today
    assert future_cashflows(date(2025, 1, 15), bond.issue_date, bond.maturity_date, bond.coupon_rate) == []
    assert accrued_interest(date(2025, 1, 15), bond.issue_date, bond.maturity_date, bond.coupon_rate) == 0.0
    with pytest.raises(PricingDomainError):
        price_bond(bond, date(2025, 1, 15), curve, spread=0.01)

    # Maturity in the past
    with pytest.raises(PricingDomainError):
        price_bond(bond, date(2025, 6, 1), curve, spread=0.01)


def test_zero_coupon_bond_pricing_and_round_trip() -> None:
    curve = NelsonSiegelCurve(beta0=0.04, beta1=0.0, beta2=0.0, tau=2.0)
    zero_bond = BondTerms(
        bond_id="ZERO-1",
        issue_date=date(2024, 1, 1),
        maturity_date=date(2029, 1, 1),
        coupon_rate=0.0,
        frequency=0,
        day_count="ACT/365F",
    )
    settle = date(2025, 1, 1)
    res = price_bond(zero_bond, settle, curve, spread=0.01)
    assert res.accrued_interest == 0.0
    assert res.clean_price == pytest.approx(res.dirty_price)
    # 4 years at 5% semi-annual compounding: 100 / (1.025)^8
    assert res.dirty_price == pytest.approx(100.0 * (1.0 + 0.05 / 2.0) ** (-2.0 * (1461.0 / 365.0)), rel=1e-6)
    solved = solve_spread_from_price(zero_bond, settle, curve, res.dirty_price)
    assert solved == pytest.approx(0.01, abs=1e-8)


def test_negative_interest_rates() -> None:
    # Negative zero curve (-1.5% short end, -0.5% long end)
    tenors = [0.25, 1.0, 2.0, 5.0, 10.0]
    rates = [-0.015, -0.013, -0.010, -0.006, -0.004]
    curve = fit_nelson_siegel(tenors, rates)
    assert float(curve.zero_rate(1.0)) < 0.0

    bond = BondTerms(
        bond_id="NEG-RATE",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2027, 1, 15),
        coupon_rate=0.01,
        frequency=2,
        day_count="30/360 US",
    )
    settle = date(2025, 1, 15)
    # At negative total yield (-0.5% spread + -1.0% curve = -1.5%), price > par + coupons
    res = price_bond(bond, settle, curve, spread=0.002)
    assert res.dirty_price > 100.0
    solved = solve_spread_from_price(bond, settle, curve, res.dirty_price)
    assert solved == pytest.approx(0.002, abs=1e-8)


def test_invalid_inputs_raise_explicitly() -> None:
    curve = NelsonSiegelCurve(beta0=0.04, beta1=0.0, beta2=0.0, tau=2.0)
    bond = BondTerms(
        bond_id="ERR-1",
        issue_date=date(2024, 1, 1),
        maturity_date=date(2027, 1, 1),
        coupon_rate=0.05,
    )
    with pytest.raises(ValueError):
        year_fraction(date(2025, 5, 1), date(2025, 4, 1), "ACT/365F")
    with pytest.raises(PricingDomainError):
        price_bond(bond, date(2025, 1, 1), curve, spread=-3.0)
    with pytest.raises(SpreadSolveError):
        solve_spread_from_price(bond, date(2025, 1, 1), curve, float("nan"))
    with pytest.raises(SpreadSolveError):
        solve_spread_from_price(bond, date(2025, 1, 1), curve, -10.0)

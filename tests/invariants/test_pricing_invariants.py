"""Hypothesis property/invariant tests for fixed-income pricing and spread solving."""

from __future__ import annotations

import math
from datetime import date, timedelta

from hypothesis import given, settings
from hypothesis import strategies as st

from valuation.curve import NelsonSiegelCurve
from valuation.pricing import BondTerms, price_bond, solve_spread_from_price

_DAY_COUNTS = st.sampled_from(["30/360 US", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT ICMA"])
_FREQUENCIES = st.sampled_from([1, 2, 4])


@st.composite
def valid_bond_and_curve(draw):
    issue = draw(st.dates(min_value=date(2018, 1, 1), max_value=date(2024, 1, 1)))
    tenor_days = draw(st.integers(min_value=400, max_value=3650))
    maturity = issue + timedelta(days=tenor_days)
    settle_offset = draw(st.integers(min_value=1, max_value=tenor_days - 30))
    settle = issue + timedelta(days=settle_offset)
    freq = draw(_FREQUENCIES)
    day_count = draw(_DAY_COUNTS)
    coupon = draw(st.floats(min_value=0.0, max_value=0.15, allow_nan=False, allow_infinity=False))

    bond = BondTerms(
        bond_id="HYP-BOND",
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=coupon,
        frequency=freq,
        day_count=day_count,
    )
    beta0 = draw(st.floats(min_value=-0.01, max_value=0.10, allow_nan=False, allow_infinity=False))
    beta1 = draw(st.floats(min_value=-0.03, max_value=0.03, allow_nan=False, allow_infinity=False))
    beta2 = draw(st.floats(min_value=-0.03, max_value=0.03, allow_nan=False, allow_infinity=False))
    tau = draw(st.floats(min_value=0.3, max_value=5.0, allow_nan=False, allow_infinity=False))
    curve = NelsonSiegelCurve(beta0=beta0, beta1=beta1, beta2=beta2, tau=tau)
    return bond, settle, curve


@given(
    data=valid_bond_and_curve(),
    s1=st.floats(min_value=0.0, max_value=0.15, allow_nan=False, allow_infinity=False),
    ds=st.floats(min_value=1e-5, max_value=0.10, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=60, deadline=None)
def test_price_strictly_decreases_with_spread(data, s1: float, ds: float) -> None:
    bond, settle, curve = data
    s2 = s1 + ds
    p1 = price_bond(bond, settle, curve, spread=s1)
    p2 = price_bond(bond, settle, curve, spread=s2)
    assert math.isfinite(p1.dirty_price) and math.isfinite(p2.dirty_price)
    assert p2.dirty_price < p1.dirty_price
    assert p2.clean_price < p1.clean_price


@given(
    data=valid_bond_and_curve(),
    spread=st.floats(min_value=0.0, max_value=0.12, allow_nan=False, allow_infinity=False),
    dy=st.floats(min_value=1e-4, max_value=0.05, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=50, deadline=None)
def test_price_strictly_decreases_when_curve_shifts_up(data, spread: float, dy: float) -> None:
    bond, settle, curve = data
    shifted_curve = NelsonSiegelCurve(
        beta0=curve.beta0 + dy,
        beta1=curve.beta1,
        beta2=curve.beta2,
        tau=curve.tau,
    )
    p_base = price_bond(bond, settle, curve, spread=spread)
    p_up = price_bond(bond, settle, shifted_curve, spread=spread)
    assert p_up.dirty_price < p_base.dirty_price


@given(
    data=valid_bond_and_curve(),
    spread=st.floats(min_value=0.0, max_value=0.15, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=50, deadline=None)
def test_price_spread_round_trip_and_determinism(data, spread: float) -> None:
    bond, settle, curve = data
    r1 = price_bond(bond, settle, curve, spread=spread)
    r2 = price_bond(bond, settle, curve, spread=spread)
    assert r1 == r2
    solved = solve_spread_from_price(bond, settle, curve, r1.dirty_price, price_type="dirty")
    assert abs(solved - spread) < 1e-7

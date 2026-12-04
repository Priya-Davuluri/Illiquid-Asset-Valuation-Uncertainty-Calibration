"""Unit tests for day counts, schedules, accrued interest, curve fit, and bond pricing."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from valuation.cashflows import accrued_interest, future_cashflows, generate_schedule
from valuation.curve import NelsonSiegelCurve, bootstrap_zero_rates, fit_nelson_siegel
from valuation.daycount import adjust_business_day, year_fraction
from valuation.pricing import (
    BondTerms,
    SpreadSolveError,
    UnsupportedInstrumentError,
    price_bond,
    solve_spread_from_price,
)


def test_day_counts_hand_worked() -> None:
    # 30/360 US: Jan 31 -> Mar 31 = (0)*360 + 2*30 + (30-30) = 60/360
    assert year_fraction(date(2024, 1, 31), date(2024, 3, 31), "30/360 US") == pytest.approx(60.0 / 360.0)
    # 30/360 US: Feb 29 (leap EOM) -> Mar 31: d1=30, d2=30 -> 30/360
    assert year_fraction(date(2024, 2, 29), date(2024, 3, 31), "30/360 US") == pytest.approx(30.0 / 360.0)
    # 30/360 US vs 30E/360: Jan 31 -> Feb 28 (non-leap):
    # US: d1=30, d2=28 (not Feb-Feb) => 28/360; 30E/360: d1=30, d2=28 => 28/360
    assert year_fraction(date(2023, 1, 31), date(2023, 2, 28), "30/360 US") == pytest.approx(28.0 / 360.0)
    # 30/360 US vs 30E/360 on Jan 30 -> Mar 31:
    # US: d1=30, d2=30 => 60/360; 30E/360: d1=30, d2=30 => 60/360
    assert year_fraction(date(2023, 1, 30), date(2023, 3, 31), "30E/360") == pytest.approx(60.0 / 360.0)
    # 30/360 US vs 30E/360 on Feb 28 2023 -> Mar 31 2023:
    # US: Feb EOM => d1=30, so d2=31 becomes 30 => 30/360
    # 30E/360: d1=28, d2=30 => 32/360
    assert year_fraction(date(2023, 2, 28), date(2023, 3, 31), "30/360 US") == pytest.approx(30.0 / 360.0)
    assert year_fraction(date(2023, 2, 28), date(2023, 3, 31), "30E/360") == pytest.approx(32.0 / 360.0)

    # ACT/360 and ACT/365F across leap day (2024-02-01 to 2024-03-01 = 29 days)
    assert year_fraction(date(2024, 2, 1), date(2024, 3, 1), "ACT/360") == pytest.approx(29.0 / 360.0)
    assert year_fraction(date(2024, 2, 1), date(2024, 3, 1), "ACT/365F") == pytest.approx(29.0 / 365.0)

    # ACT/ACT ICMA semi-annual coupon period [2024-01-15, 2024-07-15] = 182 days
    # Accrual [2024-01-15, 2024-04-15] = 91 days => 91 / (2 * 182) = 0.25
    yf_icma = year_fraction(
        date(2024, 1, 15),
        date(2024, 4, 15),
        "ACT/ACT ICMA",
        frequency=2,
        ref_start=date(2024, 1, 15),
        ref_end=date(2024, 7, 15),
    )
    assert yf_icma == pytest.approx(91.0 / (2.0 * 182.0))


def test_schedule_stub_eom_and_business_day() -> None:
    # Short front stub: issue 2024-03-01, maturity 2025-07-15, semi-annual => dates:
    # 2024-07-15 (stub), 2025-01-15, 2025-07-15
    sched = generate_schedule(
        issue_date=date(2024, 3, 1),
        maturity_date=date(2025, 7, 15),
        coupon_rate=0.06,
        frequency=2,
        day_count="30/360 US",
        face_value=100.0,
    )
    assert len(sched) == 3
    assert sched[0].is_stub is True
    assert sched[0].accrual_start == date(2024, 3, 1)
    assert sched[0].accrual_end == date(2024, 7, 15)
    # 30/360 from Mar 1 to Jul 15 = 4*30 + 14 = 134 days vs 180 regular days
    assert sched[0].coupon_amount == pytest.approx(3.0 * (134.0 / 180.0))
    assert sched[1].is_stub is False
    assert sched[1].coupon_amount == pytest.approx(3.0)
    assert sched[2].principal_amount == pytest.approx(100.0)

    # EOM rule: maturity 2025-02-28 semi-annual back to 2024-02-29
    eom_sched = generate_schedule(
        issue_date=date(2024, 2, 29),
        maturity_date=date(2025, 2, 28),
        coupon_rate=0.05,
        frequency=2,
        eom=True,
    )
    assert [cf.accrual_end for cf in eom_sched] == [date(2024, 8, 31), date(2025, 2, 28)]

    # Business-day adjustment: 2025-08-31 is Sunday
    assert adjust_business_day(date(2025, 8, 31), "FOLLOWING") == date(2025, 9, 1)
    assert adjust_business_day(date(2025, 8, 31), "MODIFIED_FOLLOWING") == date(2025, 8, 29)


def test_accrued_interest_and_dirty_clean_identity() -> None:
    bond = BondTerms(
        bond_id="TEST-BOND-1",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        coupon_rate=0.06,
        frequency=2,
        day_count="30/360 US",
        face_value=100.0,
    )
    settle = date(2024, 4, 15)  # 90/360 = 0.25 years into coupon period => 1.50 accrued
    ai = accrued_interest(
        settlement_date=settle,
        issue_date=bond.issue_date,
        maturity_date=bond.maturity_date,
        coupon_rate=bond.coupon_rate,
        frequency=bond.frequency,
        day_count=bond.day_count,
        face_value=bond.face_value,
    )
    assert ai == pytest.approx(1.50)

    curve = NelsonSiegelCurve(beta0=0.05, beta1=-0.01, beta2=0.005, tau=2.0)
    res = price_bond(bond, settle, curve, spread=0.015)
    assert res.dirty_price == pytest.approx(res.clean_price + res.accrued_interest)
    assert res.accrued_interest == pytest.approx(1.50)


def test_nelson_siegel_fit_and_bootstrap() -> None:
    true_curve = NelsonSiegelCurve(beta0=0.055, beta1=-0.02, beta2=0.012, tau=1.8)
    tenors = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0])
    zeros = np.asarray(true_curve.zero_rate(tenors))
    fitted = fit_nelson_siegel(tenors, zeros)
    pred = np.asarray(fitted.zero_rate(tenors))
    assert np.max(np.abs(pred - zeros)) < 1e-6
    # Asymptotic extrapolation approaches beta0 as t grows large
    assert abs(float(fitted.zero_rate(1000.0)) - fitted.beta0) < 5e-4

    # Par bootstrapping on flat 5% par curve with a NaN gap recovers ~5% zero rates
    par_tenors = np.array([0.5, 1.0, 2.0, 3.0, 5.0])
    par_yields = np.array([5.0, np.nan, 5.0, 5.0, 5.0])
    bt_t, bt_z = bootstrap_zero_rates(par_tenors, par_yields, frequency=2, yields_in_percent=True)
    assert len(bt_t) == 4
    assert np.allclose(bt_z, 0.05, atol=1e-4)


def test_price_spread_round_trip_and_callable() -> None:
    curve = NelsonSiegelCurve(beta0=0.045, beta1=-0.008, beta2=0.01, tau=2.0)
    bond = BondTerms(
        bond_id="CORP-1",
        issue_date=date(2023, 6, 15),
        maturity_date=date(2028, 6, 15),
        coupon_rate=0.065,
        frequency=2,
        day_count="30/360 US",
    )
    settle = date(2025, 3, 10)
    true_spread = 0.0215
    priced = price_bond(bond, settle, curve, spread=true_spread)

    solved_dirty = solve_spread_from_price(bond, settle, curve, priced.dirty_price, price_type="dirty")
    solved_clean = solve_spread_from_price(bond, settle, curve, priced.clean_price, price_type="clean")
    assert solved_dirty == pytest.approx(true_spread, abs=1e-8)
    assert solved_clean == pytest.approx(true_spread, abs=1e-8)

    # Infeasible price above maximum possible PV raises SpreadSolveError
    with pytest.raises(SpreadSolveError):
        solve_spread_from_price(bond, settle, curve, 5000.0, price_type="dirty")

    # Callable without call terms raises UnsupportedInstrumentError (never ignored silently)
    bad_callable = BondTerms(
        bond_id="CALL-BAD",
        issue_date=date(2023, 6, 15),
        maturity_date=date(2030, 6, 15),
        coupon_rate=0.07,
        is_callable=True,
    )
    with pytest.raises(UnsupportedInstrumentError):
        price_bond(bad_callable, settle, curve, spread=0.01)

    # Callable with call terms prices to worst and emits explicit warning flag
    good_callable = BondTerms(
        bond_id="CALL-OK",
        issue_date=date(2023, 6, 15),
        maturity_date=date(2030, 6, 15),
        coupon_rate=0.09,
        is_callable=True,
        call_date=date(2026, 6, 15),
        call_price=100.0,
    )
    res_call = price_bond(good_callable, settle, curve, spread=0.005)
    assert "CALLABLE_PRICED_TO_WORST" in res_call.warning_flags
    solved_call = solve_spread_from_price(good_callable, settle, curve, res_call.dirty_price, price_type="dirty")
    assert solved_call == pytest.approx(0.005, abs=1e-7)
    assert len(future_cashflows(settle, bond.issue_date, bond.maturity_date, bond.coupon_rate)) == 7

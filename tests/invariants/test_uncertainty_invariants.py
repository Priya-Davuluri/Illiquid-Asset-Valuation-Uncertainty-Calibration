"""Invariant tests for conformal interval nesting, staleness monotonicity, determinism, and coverage."""

from __future__ import annotations

import math

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from valuation.features import PointInTimeFeatureStore, get_curve_as_of, solve_historical_trade_spreads
from valuation.model import MonotonicLightGBMModel, time_ordered_split
from valuation.synthetic import generate_synthetic_dataset
from valuation.uncertainty import (
    AdaptiveConfig,
    build_valuation_outputs,
    build_valuation_outputs_point_in_time,
    fit_conformal_calibrator,
)


def _setup_conformal_pipeline(seed: int = 31):
    # Generate a dataset with non-stress test split first to verify exchangeable coverage too
    ds = generate_synthetic_dataset(seed=seed, n_bonds=140, n_business_days=300, stress_days=2, n_requests=20)
    bonds_by_id = {b.bond_id: b for b in ds.bonds}
    solved = solve_historical_trade_spreads(bonds_by_id, ds.trades, ds.curves_by_date)
    splits = time_ordered_split(solved)
    store = PointInTimeFeatureStore(bonds_by_id, ds.curves_by_date, solved)
    sorted_curve_dates = sorted(ds.curves_by_date.keys())

    x_tr, y_tr, _ = store.build_matrix_for_trades(splits.train_trades)
    x_sc, y_sc, _ = store.build_matrix_for_trades(splits.scale_trades)
    x_ca, y_ca, _ = store.build_matrix_for_trades(splits.cal_trades)
    x_te, y_te, meta_te = store.build_matrix_for_trades(splits.test_trades)

    model = MonotonicLightGBMModel(seed=seed).fit(x_tr, y_tr)
    cal = fit_conformal_calibrator(x_tr, x_sc, y_sc, model.predict(x_sc), x_ca, y_ca, model.predict(x_ca))

    test_bonds = [bonds_by_id[str(bid)] for bid in meta_te["bond_id"]]
    test_dates = list(meta_te["date"])
    test_curves = [get_curve_as_of(ds.curves_by_date, sorted_curve_dates, d) for d in test_dates]
    yhat_te = model.predict(x_te)
    outputs = build_valuation_outputs(test_bonds, test_dates, test_curves, x_te, yhat_te, cal)
    return x_te, y_te, yhat_te, test_bonds, test_dates, test_curves, cal, outputs


_X_TE, _Y_TE, _YHAT_TE, _B_TE, _D_TE, _C_TE, _CAL, _OUTS = _setup_conformal_pipeline()


def test_interval_nesting_and_finiteness_across_all_outputs() -> None:
    for out in _OUTS:
        vals = [
            out.point_clean_price,
            out.point_dirty_price,
            out.accrued_interest,
            out.predicted_spread_bps,
            out.interval_80.spread_lower_bps,
            out.interval_80.spread_upper_bps,
            out.interval_90.spread_lower_bps,
            out.interval_90.spread_upper_bps,
            out.interval_95.spread_lower_bps,
            out.interval_95.spread_upper_bps,
            out.interval_80.price_lower,
            out.interval_80.price_upper,
            out.interval_90.price_lower,
            out.interval_90.price_upper,
            out.interval_95.price_lower,
            out.interval_95.price_upper,
        ]
        assert all(math.isfinite(v) for v in vals)

        # Spread nesting: 95_lo <= 90_lo <= 80_lo <= point <= 80_hi <= 90_hi <= 95_hi
        assert out.interval_95.spread_lower_bps <= out.interval_90.spread_lower_bps + 1e-6
        assert out.interval_90.spread_lower_bps <= out.interval_80.spread_lower_bps + 1e-6
        assert out.interval_80.spread_lower_bps <= out.predicted_spread_bps + 1e-6
        assert out.predicted_spread_bps <= out.interval_80.spread_upper_bps + 1e-6
        assert out.interval_80.spread_upper_bps <= out.interval_90.spread_upper_bps + 1e-6
        assert out.interval_90.spread_upper_bps <= out.interval_95.spread_upper_bps + 1e-6

        # Price nesting: 95_lo <= 90_lo <= 80_lo <= point_dirty <= 80_hi <= 90_hi <= 95_hi
        assert out.interval_95.price_lower <= out.interval_90.price_lower + 1e-6
        assert out.interval_90.price_lower <= out.interval_80.price_lower + 1e-6
        assert out.interval_80.price_lower <= out.point_dirty_price + 1e-6
        assert out.point_dirty_price <= out.interval_80.price_upper + 1e-6
        assert out.interval_80.price_upper <= out.interval_90.price_upper + 1e-6
        assert out.interval_90.price_upper <= out.interval_95.price_upper + 1e-6


@given(
    row_idx=st.integers(min_value=0, max_value=len(_X_TE) - 1),
    d1=st.floats(min_value=0.0, max_value=180.0, allow_nan=False, allow_infinity=False),
    delta=st.floats(min_value=0.0, max_value=365.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=50, deadline=None)
def test_staleness_never_narrows_sigma(row_idx: int, d1: float, delta: float) -> None:
    r1 = _X_TE.iloc[[row_idx]].copy()
    r2 = _X_TE.iloc[[row_idx]].copy()
    r1["is_cold_start"] = 0.0
    r2["is_cold_start"] = 0.0
    r1["days_since_last_trade"] = d1
    r2["days_since_last_trade"] = d1 + delta
    s1 = float(_CAL.predict_sigma(r1)[0])
    s2 = float(_CAL.predict_sigma(r2)[0])
    assert s1 > 0.0 and s2 >= s1 - 1e-12

    # Turning on cold_start at same or higher days also never narrows sigma
    r3 = r2.copy()
    r3["is_cold_start"] = 1.0
    s3 = float(_CAL.predict_sigma(r3)[0])
    assert s3 >= s2 - 1e-12


def test_conformal_determinism() -> None:
    outs2 = build_valuation_outputs(_B_TE, _D_TE, _C_TE, _X_TE, _YHAT_TE, _CAL)
    assert _OUTS == outs2


def test_exchangeable_out_of_sample_empirical_coverage_within_tolerance() -> None:
    # Keep train & scale strictly in the past; randomly split stationary post-scale
    # non-stress observations 50/50 into cal and test so exchangeability holds.
    ds = generate_synthetic_dataset(seed=31, n_bonds=140, n_business_days=300, stress_days=2, n_requests=20)
    bonds_by_id = {b.bond_id: b for b in ds.bonds}
    solved = solve_historical_trade_spreads(bonds_by_id, ds.trades, ds.curves_by_date)
    splits = time_ordered_split(solved)
    store = PointInTimeFeatureStore(bonds_by_id, ds.curves_by_date, solved)
    sorted_curve_dates = sorted(ds.curves_by_date.keys())

    x_tr, y_tr, _ = store.build_matrix_for_trades(splits.train_trades)
    x_sc, y_sc, _ = store.build_matrix_for_trades(splits.scale_trades)

    stress_dates = set(ds.market_factor_df.loc[ds.market_factor_df["is_stress_regime"], "date"].tolist())
    post_scale = [t for t in (splits.cal_trades + splits.test_trades) if t.trade_date not in stress_dates]
    rng = np.random.default_rng(31)
    perm = rng.permutation(len(post_scale))
    half = len(post_scale) // 2
    cal_ex = [post_scale[i] for i in perm[:half]]
    test_ex = [post_scale[i] for i in perm[half:]]

    x_ca, y_ca, _ = store.build_matrix_for_trades(cal_ex)
    x_te, y_te, meta_te = store.build_matrix_for_trades(test_ex)

    model = MonotonicLightGBMModel(seed=31).fit(x_tr, y_tr)
    cal = fit_conformal_calibrator(x_tr, x_sc, y_sc, model.predict(x_sc), x_ca, y_ca, model.predict(x_ca))

    test_bonds = [bonds_by_id[str(bid)] for bid in meta_te["bond_id"]]
    test_dates = list(meta_te["date"])
    test_curves = [get_curve_as_of(ds.curves_by_date, sorted_curve_dates, d) for d in test_dates]
    outs = build_valuation_outputs(test_bonds, test_dates, test_curves, x_te, model.predict(x_te), cal)

    n = len(outs)
    assert n >= 150
    for level, getter in (
        (0.80, lambda o: o.interval_80),
        (0.90, lambda o: o.interval_90),
        (0.95, lambda o: o.interval_95),
    ):
        cov = float(
            np.mean(
                [
                    getter(outs[i]).spread_lower_bps <= y_te[i] <= getter(outs[i]).spread_upper_bps
                    for i in range(n)
                ]
            )
        )
        # Finite-sample binomial tolerance (~3 standard errors around target coverage)
        tol = 3.0 * math.sqrt(level * (1.0 - level) / n) + 0.02
        assert abs(cov - level) <= tol, f"Coverage {cov:.3f} outside {level:.2f} +/- {tol:.3f} (n={n})"


def test_point_in_time_adaptive_predict_has_no_future_leakage() -> None:
    ds = generate_synthetic_dataset(seed=19, n_bonds=60, n_business_days=160, stress_days=25, n_requests=15)
    bonds_by_id = {b.bond_id: b for b in ds.bonds}
    solved = solve_historical_trade_spreads(bonds_by_id, ds.trades, ds.curves_by_date)
    splits = time_ordered_split(solved)
    store_full = PointInTimeFeatureStore(bonds_by_id, ds.curves_by_date, solved)

    x_tr, y_tr, _ = store_full.build_matrix_for_trades(splits.train_trades)
    x_sc, y_sc, _ = store_full.build_matrix_for_trades(splits.scale_trades)
    x_ca, y_ca, _ = store_full.build_matrix_for_trades(splits.cal_trades)
    model = MonotonicLightGBMModel(seed=19).fit(x_tr, y_tr)
    cal = fit_conformal_calibrator(
        x_tr, x_sc, y_sc, model.predict(x_sc), x_ca, y_ca, model.predict(x_ca), scale_end=splits.scale_end
    )

    val_date = splits.test_trades[len(splits.test_trades) // 2].trade_date
    target_bonds = ds.bonds[:5]
    val_dates = [val_date] * len(target_bonds)
    curves = [ds.curves_by_date[val_date]] * len(target_bonds)

    x_full = store_full.build_matrix_for_requests(
        [type("Req", (), {"bond_id": b.bond_id, "valuation_date": val_date})() for b in target_bonds]
    )[0]
    outs_full = build_valuation_outputs_point_in_time(
        target_bonds, val_dates, curves, x_full, model.predict(x_full), model, cal, store_full, solved, adaptive=True
    )

    # Truncate all trades >= val_date and re-run adaptive predict
    past_solved = [t for t in solved if t.trade_date < val_date]
    store_past = PointInTimeFeatureStore(bonds_by_id, {d: c for d, c in ds.curves_by_date.items() if d <= val_date}, past_solved)
    x_past = store_past.build_matrix_for_requests(
        [type("Req", (), {"bond_id": b.bond_id, "valuation_date": val_date})() for b in target_bonds]
    )[0]
    outs_past = build_valuation_outputs_point_in_time(
        target_bonds, val_dates, curves, x_past, model.predict(x_past), model, cal, store_past, past_solved, adaptive=True
    )
    assert outs_full == outs_past

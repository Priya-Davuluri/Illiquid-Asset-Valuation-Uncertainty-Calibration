"""Edge-case tests for conformal calibration and warning flags."""

from __future__ import annotations

import numpy as np
import pytest

from valuation.features import PointInTimeFeatureStore, solve_historical_trade_spreads
from valuation.model import MonotonicLightGBMModel, time_ordered_split
from valuation.schemas import BondReference, ValuationRequest
from valuation.synthetic import generate_synthetic_dataset
from valuation.uncertainty import (
    InsufficientCalibrationDataError,
    build_valuation_outputs,
    finite_sample_conformal_quantile,
    fit_conformal_calibrator,
)


def test_insufficient_calibration_data_raises_explicitly() -> None:
    # n=18 is too small for 95% conformal quantile: ceil(19 * 0.95) = 19 > 18
    with pytest.raises(InsufficientCalibrationDataError, match="insufficient calibration data"):
        finite_sample_conformal_quantile(np.ones(18), 0.95)

    with pytest.raises(InsufficientCalibrationDataError, match="insufficient calibration data"):
        finite_sample_conformal_quantile(np.array([]), 0.80)


def test_small_calibration_split_triggers_insufficient_data_error() -> None:
    ds = generate_synthetic_dataset(seed=3, n_bonds=50, n_business_days=120, stress_days=15, n_requests=10)
    bonds_by_id = {b.bond_id: b for b in ds.bonds}
    solved = solve_historical_trade_spreads(bonds_by_id, ds.trades, ds.curves_by_date)
    splits = time_ordered_split(solved)
    store = PointInTimeFeatureStore(bonds_by_id, ds.curves_by_date, solved)

    x_tr, y_tr, _ = store.build_matrix_for_trades(splits.train_trades)
    x_sc, y_sc, _ = store.build_matrix_for_trades(splits.scale_trades)
    x_ca, y_ca, _ = store.build_matrix_for_trades(splits.cal_trades)
    model = MonotonicLightGBMModel(seed=3).fit(x_tr, y_tr)

    with pytest.raises(InsufficientCalibrationDataError, match="insufficient calibration data"):
        fit_conformal_calibrator(
            x_tr,
            x_sc,
            y_sc,
            model.predict(x_sc),
            x_ca.iloc[:10],
            y_ca[:10],
            model.predict(x_ca.iloc[:10]),
        )


def test_cold_start_unknown_rating_unseen_sector_and_ood_warnings() -> None:
    ds = generate_synthetic_dataset(seed=8, n_bonds=60, n_business_days=140, stress_days=20, n_requests=10)
    val_date = max(ds.curves_by_date.keys())
    curve = ds.curves_by_date[val_date]

    edge_bond = BondReference(
        bond_id="EDGE-OOD-1",
        issue_date=ds.bonds[0].issue_date,
        maturity_date=val_date.replace(year=val_date.year + 45),  # > 30y max curve tenor -> extrapolated OOD
        coupon_rate=0.05,
        frequency=2,
        day_count="30/360 US",
        rating="NR",
        sector="QuantumMining",
        seniority="Subordinated",
        issue_size=5_000_000.0,
    )
    bonds_by_id = {b.bond_id: b for b in ds.bonds}
    bonds_by_id[edge_bond.bond_id] = edge_bond

    solved = solve_historical_trade_spreads(bonds_by_id, ds.trades, ds.curves_by_date)
    splits = time_ordered_split(solved)
    store = PointInTimeFeatureStore(bonds_by_id, ds.curves_by_date, solved)
    x_tr, y_tr, _ = store.build_matrix_for_trades(splits.train_trades)
    x_sc, y_sc, _ = store.build_matrix_for_trades(splits.scale_trades)
    x_ca, y_ca, _ = store.build_matrix_for_trades(splits.cal_trades)

    model = MonotonicLightGBMModel(seed=8).fit(x_tr, y_tr)
    cal = fit_conformal_calibrator(x_tr, x_sc, y_sc, model.predict(x_sc), x_ca, y_ca, model.predict(x_ca))

    x_edge, _ = store.build_matrix_for_requests([ValuationRequest(bond_id=edge_bond.bond_id, valuation_date=val_date)])
    outs = build_valuation_outputs([edge_bond], [val_date], [curve], x_edge, model.predict(x_edge), cal)
    flags = set(outs[0].warning_flags)
    assert {"COLD_START", "UNKNOWN_RATING", "UNSEEN_SECTOR", "OUT_OF_DISTRIBUTION", "MANUAL_REVIEW"}.issubset(flags)
    assert outs[0].confidence_grade == "D"

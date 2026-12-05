"""Unit tests for normalized split conformal uncertainty calibration."""

from __future__ import annotations

import numpy as np
import pytest

from valuation.features import PointInTimeFeatureStore, get_curve_as_of, solve_historical_trade_spreads
from valuation.model import MonotonicLightGBMModel, time_ordered_split
from valuation.synthetic import generate_synthetic_dataset
from valuation.uncertainty import (
    build_valuation_outputs,
    finite_sample_conformal_quantile,
    fit_conformal_calibrator,
    rolling_recalibrate_quantiles,
)


def test_finite_sample_conformal_quantile_exact_rank() -> None:
    scores = np.arange(1, 21, dtype=float)  # n=20 => 1..20
    # level=0.95 => ceil(21 * 0.95) = ceil(19.95) = 20 => score 20.0
    assert finite_sample_conformal_quantile(scores, 0.95) == pytest.approx(20.0)
    # level=0.80 => ceil(21 * 0.80) = ceil(16.8) = 17 => score 17.0
    assert finite_sample_conformal_quantile(scores, 0.80) == pytest.approx(17.0)


def test_conformal_end_to_end_outputs_and_rolling_recalibration() -> None:
    ds = generate_synthetic_dataset(seed=17, n_bonds=80, n_business_days=180, stress_days=30, n_requests=20)
    bonds_by_id = {b.bond_id: b for b in ds.bonds}
    solved = solve_historical_trade_spreads(bonds_by_id, ds.trades, ds.curves_by_date)
    splits = time_ordered_split(solved)
    store = PointInTimeFeatureStore(bonds_by_id, ds.curves_by_date, solved)
    sorted_curve_dates = sorted(ds.curves_by_date.keys())

    x_tr, y_tr, _ = store.build_matrix_for_trades(splits.train_trades)
    x_sc, y_sc, _ = store.build_matrix_for_trades(splits.scale_trades)
    x_ca, y_ca, _ = store.build_matrix_for_trades(splits.cal_trades)
    x_te, y_te, meta_te = store.build_matrix_for_trades(splits.test_trades)

    model = MonotonicLightGBMModel(seed=17).fit(x_tr, y_tr)
    cal = fit_conformal_calibrator(
        x_tr, x_sc, y_sc, model.predict(x_sc), x_ca, y_ca, model.predict(x_ca)
    )
    assert cal.status == "calibrated"

    test_bonds = [bonds_by_id[str(bid)] for bid in meta_te["bond_id"]]
    test_dates = list(meta_te["date"])
    test_curves = [get_curve_as_of(ds.curves_by_date, sorted_curve_dates, d) for d in test_dates]
    outputs = build_valuation_outputs(test_bonds, test_dates, test_curves, x_te, model.predict(x_te), cal)
    assert len(outputs) == len(x_te)
    assert all(o.confidence_grade in ("A", "B", "C", "D") for o in outputs)

    rolled = rolling_recalibrate_quantiles(cal, x_te, y_te, model.predict(x_te), window=50)
    assert rolled.status == "rolling_calibrated"
    assert rolled.global_quantiles[0.80] <= rolled.global_quantiles[0.90] <= rolled.global_quantiles[0.95]

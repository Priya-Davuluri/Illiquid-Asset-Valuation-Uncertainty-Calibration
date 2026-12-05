"""Unit tests for point-in-time features, time-ordered splits, and spread models."""

from __future__ import annotations

import numpy as np

from valuation.features import PointInTimeFeatureStore, solve_historical_trade_spreads
from valuation.model import (
    MonotonicLightGBMModel,
    RatingTenorMedianModel,
    RidgeSpreadModel,
    regression_metrics,
    time_ordered_split,
)
from valuation.schemas import BondReference, ValuationRequest
from valuation.synthetic import generate_synthetic_dataset


def test_time_ordered_splits_and_three_models() -> None:
    ds = generate_synthetic_dataset(seed=11, n_bonds=60, n_business_days=160, stress_days=25, n_requests=20)
    bonds_by_id = {b.bond_id: b for b in ds.bonds}
    solved = solve_historical_trade_spreads(bonds_by_id, ds.trades, ds.curves_by_date)
    splits = time_ordered_split(solved)

    assert splits.train_end < splits.scale_end < splits.cal_end
    assert all(t.trade_date <= splits.train_end for t in splits.train_trades)
    assert all(splits.train_end < t.trade_date <= splits.scale_end for t in splits.scale_trades)
    assert all(splits.scale_end < t.trade_date <= splits.cal_end for t in splits.cal_trades)
    assert all(t.trade_date > splits.cal_end for t in splits.test_trades)

    store = PointInTimeFeatureStore(bonds_by_id, ds.curves_by_date, solved)
    x_train, y_train, _ = store.build_matrix_for_trades(splits.train_trades)
    x_test, y_test, _ = store.build_matrix_for_trades(splits.test_trades)

    for model in (RatingTenorMedianModel(), RidgeSpreadModel(), MonotonicLightGBMModel(seed=11)):
        model.fit(x_train, y_train)
        preds = model.predict(x_test)
        assert preds.shape == (len(x_test),)
        assert np.all(np.isfinite(preds))
        m = regression_metrics(y_test, preds)
        assert m["mae_bps"] >= 0.0 and np.isfinite(m["rmse_bps"])


def test_cold_start_and_unseen_sector_prediction() -> None:
    ds = generate_synthetic_dataset(seed=21, n_bonds=50, n_business_days=100, stress_days=15, n_requests=10)
    last_date = max(ds.curves_by_date.keys())
    cold_bond = BondReference(
        bond_id="COLD-UNSEEN-1",
        issue_date=ds.bonds[0].issue_date,
        maturity_date=ds.bonds[0].maturity_date,
        coupon_rate=0.06,
        frequency=2,
        day_count="30/360 US",
        rating="NR",  # normalizes to UNKNOWN
        sector="SpaceMining",  # unseen sector
        seniority="Senior Unsecured",
        issue_size=120_000_000.0,
    )
    bonds_by_id = {b.bond_id: b for b in ds.bonds}
    bonds_by_id[cold_bond.bond_id] = cold_bond

    solved = solve_historical_trade_spreads(bonds_by_id, ds.trades, ds.curves_by_date)
    splits = time_ordered_split(solved)
    store = PointInTimeFeatureStore(bonds_by_id, ds.curves_by_date, solved)
    x_train, y_train, _ = store.build_matrix_for_trades(splits.train_trades)

    model = MonotonicLightGBMModel(seed=21).fit(x_train, y_train)
    x_cold, reqs = store.build_matrix_for_requests([ValuationRequest(bond_id=cold_bond.bond_id, valuation_date=last_date)])
    assert len(reqs) == 1
    assert float(x_cold.loc[0, "is_cold_start"]) == 1.0
    assert float(x_cold.loc[0, "rating_is_unknown"]) == 1.0
    assert float(x_cold.loc[0, "sector_is_unseen"]) == 1.0
    pred = model.predict(x_cold)
    assert pred.shape == (1,) and np.isfinite(pred[0])

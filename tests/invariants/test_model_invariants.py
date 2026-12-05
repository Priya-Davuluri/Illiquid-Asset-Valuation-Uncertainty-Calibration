"""Invariant tests for future-data leakage, rating monotonicity, and determinism."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from valuation.features import FEATURE_COLUMNS, PointInTimeFeatureStore, solve_historical_trade_spreads
from valuation.model import MonotonicLightGBMModel, time_ordered_split
from valuation.schemas import RATING_ORDER
from valuation.synthetic import generate_synthetic_dataset


def _fit_reference_model():
    ds = generate_synthetic_dataset(seed=5, n_bonds=50, n_business_days=120, stress_days=20, n_requests=10)
    bonds_by_id = {b.bond_id: b for b in ds.bonds}
    solved = solve_historical_trade_spreads(bonds_by_id, ds.trades, ds.curves_by_date)
    splits = time_ordered_split(solved)
    store = PointInTimeFeatureStore(bonds_by_id, ds.curves_by_date, solved)
    x_train, y_train, _ = store.build_matrix_for_trades(splits.train_trades)
    model = MonotonicLightGBMModel(seed=5).fit(x_train, y_train)
    return ds, bonds_by_id, solved, store, x_train, y_train, model


_DS, _BONDS_BY_ID, _SOLVED, _STORE, _X_TRAIN, _Y_TRAIN, _MODEL = _fit_reference_model()


def test_no_future_data_leakage_in_features_or_predictions() -> None:
    target_bond = _DS.bonds[0]
    all_dates = sorted(_DS.curves_by_date.keys())
    val_date = all_dates[len(all_dates) // 2]

    # Baseline features using full dataset (including trades on/after val_date)
    feat_full = _STORE.build_row(target_bond, val_date)

    # Truncated dataset: drop ALL trades on or after val_date, and perturb curves strictly > val_date
    past_only_trades = [tr for tr in _SOLVED if tr.trade_date < val_date]
    past_only_curves = {d: c for d, c in _DS.curves_by_date.items() if d <= val_date}
    store_past = PointInTimeFeatureStore(_BONDS_BY_ID, past_only_curves, past_only_trades)
    feat_past = store_past.build_row(target_bond, val_date)

    assert feat_full == feat_past

    # Also verify same-day trade on val_date itself is excluded (strictly < val_date)
    same_day_trades = [tr for tr in _SOLVED if tr.trade_date <= val_date]
    store_same_day = PointInTimeFeatureStore(_BONDS_BY_ID, past_only_curves, same_day_trades)
    feat_same_day = store_same_day.build_row(target_bond, val_date)
    assert feat_same_day == feat_past

    # Predictions must be bit-identical
    df1 = pd.DataFrame([feat_full], columns=list(FEATURE_COLUMNS))
    df2 = pd.DataFrame([feat_past], columns=list(FEATURE_COLUMNS))
    assert np.array_equal(_MODEL.predict(df1), _MODEL.predict(df2))


def test_fixed_seed_determinism() -> None:
    m1 = MonotonicLightGBMModel(seed=5).fit(_X_TRAIN, _Y_TRAIN)
    m2 = MonotonicLightGBMModel(seed=5).fit(_X_TRAIN, _Y_TRAIN)
    p1 = m1.predict(_X_TRAIN)
    p2 = m2.predict(_X_TRAIN)
    assert np.array_equal(p1, p2)


@given(
    row_idx=st.integers(min_value=0, max_value=len(_X_TRAIN) - 1),
    r_low=st.integers(min_value=0, max_value=5),
    delta=st.integers(min_value=1, max_value=6),
)
@settings(max_examples=40, deadline=None)
def test_worse_rating_never_lowers_predicted_spread(row_idx: int, r_low: int, delta: int) -> None:
    r_high = min(6, r_low + delta)
    base = _X_TRAIN.iloc[[row_idx]].copy()
    worse = _X_TRAIN.iloc[[row_idx]].copy()
    base["rating_ordinal"] = float(r_low)
    worse["rating_ordinal"] = float(r_high)
    p_base = float(_MODEL.predict(base)[0])
    p_worse = float(_MODEL.predict(worse)[0])
    assert p_worse >= p_base - 1e-12


def test_end_to_end_pipeline_rating_degradation_never_lowers_spread() -> None:
    """Degrading bond.rating end-to-end (including dependent comp features) never lowers spread."""
    val_date = max(_DS.curves_by_date.keys())
    ratings_seq = list(RATING_ORDER) + ["UNKNOWN"]
    for bond in _DS.bonds[:25]:
        preds = []
        for rtg in ratings_seq:
            b_mod = bond.model_copy(update={"rating": rtg})
            feat = _STORE.build_row(b_mod, val_date)
            p = float(_MODEL.predict(pd.DataFrame([feat], columns=list(FEATURE_COLUMNS)))[0])
            preds.append(p)
        for p_better, p_worse in zip(preds[:-1], preds[1:]):
            assert p_worse >= p_better - 1e-12

"""Invariant tests for deterministic synthetic data generation."""

from __future__ import annotations

import numpy as np

from valuation.synthetic import generate_synthetic_dataset


def test_synthetic_determinism_and_finiteness() -> None:
    ds1 = generate_synthetic_dataset(seed=123, n_bonds=40, n_business_days=120, stress_days=25, n_requests=25)
    ds2 = generate_synthetic_dataset(seed=123, n_bonds=40, n_business_days=120, stress_days=25, n_requests=25)

    assert ds1.bonds == ds2.bonds
    assert ds1.trades == ds2.trades
    assert ds1.requests == ds2.requests
    assert ds1.curve_points_df.equals(ds2.curve_points_df)
    assert ds1.request_truth_df.equals(ds2.request_truth_df)

    assert np.all(np.isfinite(ds1.curve_points_df["zero_rate"].to_numpy()))
    assert np.all(np.isfinite(ds1.trade_truth_df["true_spread_decimal"].to_numpy()))
    assert all(t.observed_spread is None for t in ds1.trades)


def test_synthetic_has_sparse_cold_start_and_stress_widening() -> None:
    ds = generate_synthetic_dataset(seed=99, n_bonds=100, n_business_days=250, stress_days=45, n_requests=50)
    traded_ids = {t.bond_id for t in ds.trades}
    all_ids = {b.bond_id for b in ds.bonds}
    # Some cold-start bonds exist (zero trades), and active/sparse counts vary.
    assert len(traded_ids) < len(all_ids)

    truth = ds.trade_truth_df
    normal_mean = float(truth.loc[~truth["is_stress_regime"], "true_spread_decimal"].mean())
    stress_mean = float(truth.loc[truth["is_stress_regime"], "true_spread_decimal"].mean())
    assert stress_mean > normal_mean

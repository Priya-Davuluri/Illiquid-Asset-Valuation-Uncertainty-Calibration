"""Compare Rating-Tenor Median, Ridge, and Monotonic LightGBM on time-ordered synthetic splits."""

from __future__ import annotations

import time
from datetime import date

import numpy as np

from valuation.features import PointInTimeFeatureStore, solve_historical_trade_spreads
from valuation.model import (
    MonotonicLightGBMModel,
    RatingTenorMedianModel,
    RidgeSpreadModel,
    regression_metrics,
    time_ordered_split,
)
from valuation.schemas import ValuationRequest
from valuation.synthetic import generate_synthetic_dataset


def main() -> None:
    ds = generate_synthetic_dataset(
        seed=42,
        n_bonds=200,
        n_business_days=504,
        stress_days=60,
        n_requests=160,
    )
    bonds_by_id = {b.bond_id: b for b in ds.bonds}
    solved = solve_historical_trade_spreads(bonds_by_id, ds.trades, ds.curves_by_date)
    splits = time_ordered_split(solved)
    store = PointInTimeFeatureStore(bonds_by_id, ds.curves_by_date, solved)

    x_train, y_train, _ = store.build_matrix_for_trades(splits.train_trades)
    x_test, y_test, meta_test = store.build_matrix_for_trades(splits.test_trades)

    # Also evaluate cold-start & stress valuation requests falling strictly in the test period.
    stress_dates = set(ds.market_factor_df.loc[ds.market_factor_df["is_stress_regime"], "date"].tolist())
    test_req_truth = ds.request_truth_df.copy()
    test_req_truth["val_date_obj"] = test_req_truth["valuation_date"].map(date.fromisoformat)
    test_req_truth = test_req_truth[test_req_truth["val_date_obj"] > splits.cal_end].reset_index(drop=True)
    test_reqs = [
        ValuationRequest(bond_id=str(r["bond_id"]), valuation_date=r["val_date_obj"])
        for _, r in test_req_truth.iterrows()
    ]
    x_req, valid_reqs = store.build_matrix_for_requests(test_reqs)
    y_req_bps = test_req_truth["true_spread_decimal"].to_numpy() * 10_000.0
    cold_mask = (x_req["is_cold_start"] > 0.5).to_numpy() if len(x_req) else np.zeros(0, dtype=bool)
    req_stress_mask = np.array([r.valuation_date in stress_dates for r in valid_reqs], dtype=bool)

    illiquid_mask = (meta_test["trade_count_all"] <= 4).to_numpy()
    trade_stress_mask = meta_test["date"].isin(stress_dates).to_numpy()

    print(
        f"Splits: train={len(splits.train_trades)} (<={splits.train_end}), "
        f"scale={len(splits.scale_trades)} (<={splits.scale_end}), "
        f"cal={len(splits.cal_trades)} (<={splits.cal_end}), "
        f"test={len(splits.test_trades)} (>{splits.cal_end})"
    )
    print(
        f"Test slices: overall_trades={len(y_test)}, illiquid_trades={int(illiquid_mask.sum())}, "
        f"stress_trades={int(trade_stress_mask.sum())}, cold_start_reqs={int(cold_mask.sum())}, "
        f"stress_reqs={int(req_stress_mask.sum())}"
    )
    print("-" * 92)

    models = [
        RatingTenorMedianModel(),
        RidgeSpreadModel(alpha=15.0),
        MonotonicLightGBMModel(seed=42),
    ]
    for model in models:
        t0 = time.perf_counter()
        model.fit(x_train, y_train)
        fit_s = time.perf_counter() - t0

        pred_test = model.predict(x_test)
        pred_req = model.predict(x_req) if len(x_req) else np.zeros(0, dtype=float)

        m_all = regression_metrics(y_test, pred_test)
        m_ill = regression_metrics(y_test[illiquid_mask], pred_test[illiquid_mask])
        m_str = regression_metrics(y_test[trade_stress_mask], pred_test[trade_stress_mask])
        m_cold = regression_metrics(y_req_bps[cold_mask], pred_req[cold_mask])

        print(
            f"{model.name:<22} | fit={fit_s:.3f}s | "
            f"Overall MAE/RMSE={m_all['mae_bps']:.2f}/{m_all['rmse_bps']:.2f} | "
            f"Illiquid={m_ill['mae_bps']:.2f}/{m_ill['rmse_bps']:.2f} | "
            f"ColdStart={m_cold['mae_bps']:.2f}/{m_cold['rmse_bps']:.2f} | "
            f"Stress={m_str['mae_bps']:.2f}/{m_str['rmse_bps']:.2f}"
        )


if __name__ == "__main__":
    main()

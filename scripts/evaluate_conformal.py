"""Evaluate normalized split conformal intervals across overall, illiquid, cold-start, and stress slices."""

from __future__ import annotations

import time
from datetime import date

import numpy as np

from valuation.features import PointInTimeFeatureStore, get_curve_as_of, solve_historical_trade_spreads
from valuation.model import MonotonicLightGBMModel, time_ordered_split
from valuation.schemas import ValuationRequest
from valuation.synthetic import generate_synthetic_dataset
from valuation.uncertainty import (
    build_valuation_outputs,
    fit_conformal_calibrator,
    rolling_recalibrate_quantiles,
)


def _summarize_slice(name: str, y_true_bps: np.ndarray, outputs: list) -> None:
    n = len(outputs)
    if n == 0:
        print(f"{name:<22} | n=0")
        return
    c80 = np.mean([o.interval_80.spread_lower_bps <= y <= o.interval_80.spread_upper_bps for y, o in zip(y_true_bps, outputs)])
    c90 = np.mean([o.interval_90.spread_lower_bps <= y <= o.interval_90.spread_upper_bps for y, o in zip(y_true_bps, outputs)])
    c95 = np.mean([o.interval_95.spread_lower_bps <= y <= o.interval_95.spread_upper_bps for y, o in zip(y_true_bps, outputs)])
    w80 = np.mean([o.interval_80.spread_upper_bps - o.interval_80.spread_lower_bps for o in outputs])
    w90 = np.mean([o.interval_90.spread_upper_bps - o.interval_90.spread_lower_bps for o in outputs])
    w95 = np.mean([o.interval_95.spread_upper_bps - o.interval_95.spread_lower_bps for o in outputs])
    pw95 = np.mean([o.interval_95.price_upper - o.interval_95.price_lower for o in outputs])
    print(
        f"{name:<22} | n={n:<4} | "
        f"Cov 80/90/95={c80:.1%}/{c90:.1%}/{c95:.1%} | "
        f"Width(bps)={w80:.1f}/{w90:.1f}/{w95:.1f} | PriceW95={pw95:.2f}"
    )


def main() -> None:
    ds = generate_synthetic_dataset(seed=42, n_bonds=200, n_business_days=504, stress_days=60, n_requests=200)
    bonds_by_id = {b.bond_id: b for b in ds.bonds}
    solved = solve_historical_trade_spreads(bonds_by_id, ds.trades, ds.curves_by_date)
    splits = time_ordered_split(solved)
    store = PointInTimeFeatureStore(bonds_by_id, ds.curves_by_date, solved)
    sorted_curve_dates = sorted(ds.curves_by_date.keys())

    x_train, y_train, _ = store.build_matrix_for_trades(splits.train_trades)
    x_scale, y_scale, _ = store.build_matrix_for_trades(splits.scale_trades)
    x_cal, y_cal, _ = store.build_matrix_for_trades(splits.cal_trades)
    x_test, y_test, meta_test = store.build_matrix_for_trades(splits.test_trades)

    model = MonotonicLightGBMModel(seed=42).fit(x_train, y_train)
    yhat_scale = model.predict(x_scale)
    yhat_cal = model.predict(x_cal)
    yhat_test = model.predict(x_test)

    t0 = time.perf_counter()
    calibrator = fit_conformal_calibrator(
        x_train=x_train,
        x_scale=x_scale,
        y_scale_bps=y_scale,
        yhat_scale_bps=yhat_scale,
        x_cal=x_cal,
        y_cal_bps=y_cal,
        yhat_cal_bps=yhat_cal,
    )
    fit_cal_s = time.perf_counter() - t0

    test_bonds = [bonds_by_id[str(bid)] for bid in meta_test["bond_id"]]
    test_dates = list(meta_test["date"])
    test_curves = [get_curve_as_of(ds.curves_by_date, sorted_curve_dates, d) for d in test_dates]
    outputs_test = build_valuation_outputs(test_bonds, test_dates, test_curves, x_test, yhat_test, calibrator)

    stress_dates = set(ds.market_factor_df.loc[ds.market_factor_df["is_stress_regime"], "date"].tolist())
    illiquid_idx = [i for i, tc in enumerate(meta_test["trade_count_all"]) if tc <= 4]
    stress_idx = [i for i, d in enumerate(test_dates) if d in stress_dates]
    normal_idx = [i for i, d in enumerate(test_dates) if d not in stress_dates]

    # Cold-start test requests strictly after cal_end
    req_df = ds.request_truth_df.copy()
    req_df["val_date_obj"] = req_df["valuation_date"].map(date.fromisoformat)
    req_df = req_df[req_df["val_date_obj"] > splits.cal_end].reset_index(drop=True)
    reqs = [ValuationRequest(bond_id=str(r["bond_id"]), valuation_date=r["val_date_obj"]) for _, r in req_df.iterrows()]
    x_req, valid_reqs = store.build_matrix_for_requests(reqs)
    y_req_bps = req_df["true_spread_decimal"].to_numpy() * 10_000.0
    yhat_req = model.predict(x_req)
    req_bonds = [bonds_by_id[r.bond_id] for r in valid_reqs]
    req_dates = [r.valuation_date for r in valid_reqs]
    req_curves = [get_curve_as_of(ds.curves_by_date, sorted_curve_dates, d) for d in req_dates]
    outputs_req = build_valuation_outputs(req_bonds, req_dates, req_curves, x_req, yhat_req, calibrator)
    cold_idx = [i for i in range(len(valid_reqs)) if float(x_req.iloc[i]["is_cold_start"]) > 0.5]

    print(f"Conformal calibrator fit time: {fit_cal_s:.4f}s | n_scale={len(x_scale)} | n_cal={len(x_cal)}")
    print(f"Bucket counts in cal: {calibrator.bucket_counts} | Bucket quantiles active: {list(calibrator.bucket_quantiles.keys())}")
    print("-" * 100)
    _summarize_slice("Overall (test)", y_test, outputs_test)
    _summarize_slice("Normal (non-stress)", y_test[normal_idx], [outputs_test[i] for i in normal_idx])
    _summarize_slice("Illiquid (<=4 trds)", y_test[illiquid_idx], [outputs_test[i] for i in illiquid_idx])
    _summarize_slice("Cold-start (reqs)", y_req_bps[cold_idx], [outputs_req[i] for i in cold_idx])
    _summarize_slice("Stress regime", y_test[stress_idx], [outputs_test[i] for i in stress_idx])

    # Rolling recalibration on first half of test window evaluated on second half (post-shift adaptation)
    mid = len(x_test) // 2
    if mid >= 30 and len(x_test) - mid >= 30:
        rolling_cal = rolling_recalibrate_quantiles(
            calibrator, x_test.iloc[:mid], y_test[:mid], yhat_test[:mid], window=150
        )
        outputs_tail_static = outputs_test[mid:]
        outputs_tail_roll = build_valuation_outputs(
            test_bonds[mid:], test_dates[mid:], test_curves[mid:], x_test.iloc[mid:], yhat_test[mid:], rolling_cal
        )
        print("-" * 100)
        _summarize_slice("Tail Static (shift)", y_test[mid:], outputs_tail_static)
        _summarize_slice("Tail Rolling Recal", y_test[mid:], outputs_tail_roll)


if __name__ == "__main__":
    main()

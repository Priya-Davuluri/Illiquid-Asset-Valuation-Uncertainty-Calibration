"""Multi-seed evaluation of static vs. point-in-time adaptive conformal calibration."""

from __future__ import annotations

import time
from datetime import date

import numpy as np

from valuation.features import PointInTimeFeatureStore, get_curve_as_of, solve_historical_trade_spreads
from valuation.model import MonotonicLightGBMModel, time_ordered_split
from valuation.schemas import ValuationRequest
from valuation.synthetic import generate_synthetic_dataset
from valuation.uncertainty import (
    AdaptiveConfig,
    build_valuation_outputs,
    build_valuation_outputs_point_in_time,
    fit_conformal_calibrator,
)


def _agg_metrics(records: list[tuple[float, object]]) -> dict[str, float]:
    n = len(records)
    if n == 0:
        return {"n": 0, "c80": float("nan"), "c90": float("nan"), "c95": float("nan"), "w80": float("nan"), "w90": float("nan"), "w95": float("nan"), "shift": float("nan")}
    c80 = float(np.mean([o.interval_80.spread_lower_bps <= y <= o.interval_80.spread_upper_bps for y, o in records]))
    c90 = float(np.mean([o.interval_90.spread_lower_bps <= y <= o.interval_90.spread_upper_bps for y, o in records]))
    c95 = float(np.mean([o.interval_95.spread_lower_bps <= y <= o.interval_95.spread_upper_bps for y, o in records]))
    w80 = float(np.mean([o.interval_80.spread_upper_bps - o.interval_80.spread_lower_bps for _, o in records]))
    w90 = float(np.mean([o.interval_90.spread_upper_bps - o.interval_90.spread_lower_bps for _, o in records]))
    w95 = float(np.mean([o.interval_95.spread_upper_bps - o.interval_95.spread_lower_bps for _, o in records]))
    shift = float(np.mean(["MARKET_SHIFT_DETECTED" in o.warning_flags for _, o in records]))
    return {"n": n, "c80": c80, "c90": c90, "c95": c95, "w80": w80, "w90": w90, "w95": w95, "shift": shift}


def main() -> None:
    eval_seeds = [42, 7, 19, 55, 88]
    cfg = AdaptiveConfig()
    slices = ("Normal", "Stress", "Illiquid", "ColdStart", "Overall")
    buckets: dict[str, dict[str, list[tuple[float, object]]]] = {
        mode: {s: [] for s in slices} for mode in ("static", "adaptive")
    }

    t0 = time.perf_counter()
    for seed in eval_seeds:
        ds = generate_synthetic_dataset(seed=seed, n_bonds=160, n_business_days=504, stress_days=60, n_requests=160)
        bonds_by_id = {b.bond_id: b for b in ds.bonds}
        solved = solve_historical_trade_spreads(bonds_by_id, ds.trades, ds.curves_by_date)
        splits = time_ordered_split(solved)
        store = PointInTimeFeatureStore(bonds_by_id, ds.curves_by_date, solved)
        sorted_curve_dates = sorted(ds.curves_by_date.keys())
        stress_dates = set(ds.market_factor_df.loc[ds.market_factor_df["is_stress_regime"], "date"].tolist())

        x_tr, y_tr, _ = store.build_matrix_for_trades(splits.train_trades)
        x_sc, y_sc, _ = store.build_matrix_for_trades(splits.scale_trades)
        x_ca, y_ca, _ = store.build_matrix_for_trades(splits.cal_trades)
        x_te, y_te, meta_te = store.build_matrix_for_trades(splits.test_trades)

        model = MonotonicLightGBMModel(seed=seed).fit(x_tr, y_tr)
        cal = fit_conformal_calibrator(
            x_tr, x_sc, y_sc, model.predict(x_sc), x_ca, y_ca, model.predict(x_ca), scale_end=splits.scale_end
        )

        test_bonds = [bonds_by_id[str(bid)] for bid in meta_te["bond_id"]]
        test_dates = list(meta_te["date"])
        test_curves = [get_curve_as_of(ds.curves_by_date, sorted_curve_dates, d) for d in test_dates]
        yhat_te = model.predict(x_te)

        outs_static = build_valuation_outputs(test_bonds, test_dates, test_curves, x_te, yhat_te, cal)
        outs_adapt = build_valuation_outputs_point_in_time(
            test_bonds, test_dates, test_curves, x_te, yhat_te, model, cal, store, solved, adaptive=True, config=cfg
        )

        for i, (y, d, tc) in enumerate(zip(y_te, test_dates, meta_te["trade_count_all"])):
            for mode, outs in (("static", outs_static), ("adaptive", outs_adapt)):
                pair = (float(y), outs[i])
                buckets[mode]["Overall"].append(pair)
                if d in stress_dates:
                    buckets[mode]["Stress"].append(pair)
                else:
                    buckets[mode]["Normal"].append(pair)
                if int(tc) <= 4:
                    buckets[mode]["Illiquid"].append(pair)

        # Cold-start test requests strictly after cal_end
        req_df = ds.request_truth_df.copy()
        req_df["val_date_obj"] = req_df["valuation_date"].map(date.fromisoformat)
        req_df = req_df[req_df["val_date_obj"] > splits.cal_end].reset_index(drop=True)
        reqs = [ValuationRequest(bond_id=str(r["bond_id"]), valuation_date=r["val_date_obj"]) for _, r in req_df.iterrows()]
        x_req, valid_reqs = store.build_matrix_for_requests(reqs)
        if len(x_req):
            y_req = req_df["true_spread_decimal"].to_numpy() * 10_000.0
            yhat_req = model.predict(x_req)
            rb = [bonds_by_id[r.bond_id] for r in valid_reqs]
            rd = [r.valuation_date for r in valid_reqs]
            rc = [get_curve_as_of(ds.curves_by_date, sorted_curve_dates, d) for d in rd]
            req_static = build_valuation_outputs(rb, rd, rc, x_req, yhat_req, cal)
            req_adapt = build_valuation_outputs_point_in_time(
                rb, rd, rc, x_req, yhat_req, model, cal, store, solved, adaptive=True, config=cfg
            )
            for i in range(len(valid_reqs)):
                if float(x_req.iloc[i]["is_cold_start"]) > 0.5:
                    buckets["static"]["ColdStart"].append((float(y_req[i]), req_static[i]))
                    buckets["adaptive"]["ColdStart"].append((float(y_req[i]), req_adapt[i]))

    elapsed = time.perf_counter() - t0
    print(f"5-Seed Evaluation ({eval_seeds}) completed in {elapsed:.2f}s | AdaptiveConfig={cfg}")
    print("-" * 114)
    for mode in ("static", "adaptive"):
        print(f"MODE: {mode.upper()}")
        for s in slices:
            m = _agg_metrics(buckets[mode][s])
            print(
                f"  {s:<10} | n={m['n']:<4} | Cov 80/90/95={m['c80']:.1%}/{m['c90']:.1%}/{m['c95']:.1%} | "
                f"Width(bps)={m['w80']:.1f}/{m['w90']:.1f}/{m['w95']:.1f} | ShiftFlag={m['shift']:.1%}"
            )


if __name__ == "__main__":
    main()

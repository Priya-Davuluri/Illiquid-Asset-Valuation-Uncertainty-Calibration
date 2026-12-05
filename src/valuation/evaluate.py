"""Evaluation routines for spread accuracy, conformal coverage/width, and stress regimes."""

from __future__ import annotations

import time
from datetime import date
from typing import Any

import numpy as np

from valuation.features import PointInTimeFeatureStore, get_curve_as_of, solve_historical_trade_spreads
from valuation.model import (
    MonotonicLightGBMModel,
    RatingTenorMedianModel,
    RidgeSpreadModel,
    regression_metrics,
    time_ordered_split,
)
from valuation.schemas import ValuationOutput, ValuationRequest
from valuation.synthetic import SyntheticDataset
from valuation.uncertainty import (
    AdaptiveConfig,
    build_valuation_outputs,
    build_valuation_outputs_point_in_time,
    fit_conformal_calibrator,
)


def summarize_conformal_slice(y_true_bps: np.ndarray, outputs: list[ValuationOutput]) -> dict[str, float | int]:
    """Compute sample count, empirical coverage, mean spread width, and shift flag rate."""
    n = len(outputs)
    if n == 0:
        return {
            "n": 0,
            "cov_80": float("nan"),
            "cov_90": float("nan"),
            "cov_95": float("nan"),
            "width_80_bps": float("nan"),
            "width_90_bps": float("nan"),
            "width_95_bps": float("nan"),
            "price_width_95": float("nan"),
            "shift_flag_rate": float("nan"),
        }
    c80 = float(np.mean([o.interval_80.spread_lower_bps <= y <= o.interval_80.spread_upper_bps for y, o in zip(y_true_bps, outputs)]))
    c90 = float(np.mean([o.interval_90.spread_lower_bps <= y <= o.interval_90.spread_upper_bps for y, o in zip(y_true_bps, outputs)]))
    c95 = float(np.mean([o.interval_95.spread_lower_bps <= y <= o.interval_95.spread_upper_bps for y, o in zip(y_true_bps, outputs)]))
    w80 = float(np.mean([o.interval_80.spread_upper_bps - o.interval_80.spread_lower_bps for o in outputs]))
    w90 = float(np.mean([o.interval_90.spread_upper_bps - o.interval_90.spread_lower_bps for o in outputs]))
    w95 = float(np.mean([o.interval_95.spread_upper_bps - o.interval_95.spread_lower_bps for o in outputs]))
    pw95 = float(np.mean([o.interval_95.price_upper - o.interval_95.price_lower for o in outputs]))
    s_rate = float(np.mean(["MARKET_SHIFT_DETECTED" in o.warning_flags for o in outputs]))
    return {
        "n": n,
        "cov_80": round(c80, 4),
        "cov_90": round(c90, 4),
        "cov_95": round(c95, 4),
        "width_80_bps": round(w80, 2),
        "width_90_bps": round(w90, 2),
        "width_95_bps": round(w95, 2),
        "price_width_95": round(pw95, 4),
        "shift_flag_rate": round(s_rate, 4),
    }


def evaluate_synthetic_pipeline(
    ds: SyntheticDataset,
    seed: int = 42,
    adaptive_config: AdaptiveConfig | None = None,
) -> dict[str, Any]:
    """Run full chronological train/scale/cal/test evaluation on a synthetic dataset."""
    cfg = adaptive_config or AdaptiveConfig()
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

    model_results: dict[str, dict[str, Any]] = {}
    lgbm_model: MonotonicLightGBMModel | None = None
    for m in (RatingTenorMedianModel(), RidgeSpreadModel(alpha=15.0), MonotonicLightGBMModel(seed=seed)):
        t0 = time.perf_counter()
        m.fit(x_tr, y_tr)
        fit_s = time.perf_counter() - t0
        preds = m.predict(x_te)
        illiquid_mask = (meta_te["trade_count_all"] <= 4).to_numpy()
        stress_mask = meta_te["date"].isin(stress_dates).to_numpy()
        model_results[m.name] = {
            "fit_seconds": round(fit_s, 4),
            "overall": regression_metrics(y_te, preds),
            "illiquid": regression_metrics(y_te[illiquid_mask], preds[illiquid_mask]),
            "stress": regression_metrics(y_te[stress_mask], preds[stress_mask]),
        }
        if isinstance(m, MonotonicLightGBMModel):
            lgbm_model = m

    assert lgbm_model is not None
    cal = fit_conformal_calibrator(
        x_train=x_tr,
        x_scale=x_sc,
        y_scale_bps=y_sc,
        yhat_scale_bps=lgbm_model.predict(x_sc),
        x_cal=x_ca,
        y_cal_bps=y_ca,
        yhat_cal_bps=lgbm_model.predict(x_ca),
        scale_end=splits.scale_end,
    )

    test_bonds = [bonds_by_id[str(bid)] for bid in meta_te["bond_id"]]
    test_dates = list(meta_te["date"])
    test_curves = [get_curve_as_of(ds.curves_by_date, sorted_curve_dates, d) for d in test_dates]
    yhat_te = lgbm_model.predict(x_te)

    outs_static = build_valuation_outputs(test_bonds, test_dates, test_curves, x_te, yhat_te, cal)
    outs_adapt = build_valuation_outputs_point_in_time(
        test_bonds, test_dates, test_curves, x_te, yhat_te, lgbm_model, cal, store, solved, adaptive=True, config=cfg
    )

    normal_idx = [i for i, d in enumerate(test_dates) if d not in stress_dates]
    stress_idx = [i for i, d in enumerate(test_dates) if d in stress_dates]
    illiquid_idx = [i for i, tc in enumerate(meta_te["trade_count_all"]) if int(tc) <= 4]

    # Cold-start evaluation requests strictly after cal_end
    req_df = ds.request_truth_df.copy()
    req_df["val_date_obj"] = req_df["valuation_date"].map(date.fromisoformat)
    req_df = req_df[req_df["val_date_obj"] > splits.cal_end].reset_index(drop=True)
    reqs = [ValuationRequest(bond_id=str(r["bond_id"]), valuation_date=r["val_date_obj"]) for _, r in req_df.iterrows()]
    x_req, valid_reqs = store.build_matrix_for_requests(reqs)

    cold_static_summary = summarize_conformal_slice(np.zeros(0), [])
    cold_adapt_summary = summarize_conformal_slice(np.zeros(0), [])
    if len(x_req):
        y_req = req_df["true_spread_decimal"].to_numpy() * 10_000.0
        yhat_req = lgbm_model.predict(x_req)
        rb = [bonds_by_id[r.bond_id] for r in valid_reqs]
        rd = [r.valuation_date for r in valid_reqs]
        rc = [get_curve_as_of(ds.curves_by_date, sorted_curve_dates, d) for d in rd]
        r_static = build_valuation_outputs(rb, rd, rc, x_req, yhat_req, cal)
        r_adapt = build_valuation_outputs_point_in_time(
            rb, rd, rc, x_req, yhat_req, lgbm_model, cal, store, solved, adaptive=True, config=cfg
        )
        cold_idx = [i for i in range(len(valid_reqs)) if float(x_req.iloc[i]["is_cold_start"]) > 0.5]
        cold_static_summary = summarize_conformal_slice(y_req[cold_idx], [r_static[i] for i in cold_idx])
        cold_adapt_summary = summarize_conformal_slice(y_req[cold_idx], [r_adapt[i] for i in cold_idx])

    return {
        "is_synthetic": True,
        "seed": seed,
        "splits": {
            "n_train": len(splits.train_trades),
            "n_scale": len(splits.scale_trades),
            "n_cal": len(splits.cal_trades),
            "n_test": len(splits.test_trades),
            "train_end": splits.train_end.isoformat(),
            "scale_end": splits.scale_end.isoformat(),
            "cal_end": splits.cal_end.isoformat(),
        },
        "models": model_results,
        "conformal_static": {
            "overall": summarize_conformal_slice(y_te, outs_static),
            "normal": summarize_conformal_slice(y_te[normal_idx], [outs_static[i] for i in normal_idx]),
            "stress": summarize_conformal_slice(y_te[stress_idx], [outs_static[i] for i in stress_idx]),
            "illiquid": summarize_conformal_slice(y_te[illiquid_idx], [outs_static[i] for i in illiquid_idx]),
            "cold_start": cold_static_summary,
        },
        "conformal_adaptive": {
            "overall": summarize_conformal_slice(y_te, outs_adapt),
            "normal": summarize_conformal_slice(y_te[normal_idx], [outs_adapt[i] for i in normal_idx]),
            "stress": summarize_conformal_slice(y_te[stress_idx], [outs_adapt[i] for i in stress_idx]),
            "illiquid": summarize_conformal_slice(y_te[illiquid_idx], [outs_adapt[i] for i in illiquid_idx]),
            "cold_start": cold_adapt_summary,
        },
    }

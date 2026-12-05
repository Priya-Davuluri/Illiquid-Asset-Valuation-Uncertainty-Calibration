"""Evaluation routines for spread/price accuracy, subgroup coverage, SVG calibration plots, and benchmarks."""

from __future__ import annotations

import os
import platform
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from valuation.features import (
    PointInTimeFeatureStore,
    bond_ref_to_terms,
    get_curve_as_of,
    solve_historical_trade_spreads,
)
from valuation.model import (
    MonotonicLightGBMModel,
    RatingTenorMedianModel,
    RidgeSpreadModel,
    regression_metrics,
    time_ordered_split,
)
from valuation.pricing import price_bond
from valuation.schemas import RATING_ORDER, ValuationOutput, ValuationRequest
from valuation.synthetic import SyntheticDataset, generate_synthetic_dataset
from valuation.uncertainty import (
    AdaptiveConfig,
    build_valuation_outputs,
    build_valuation_outputs_point_in_time,
    fit_conformal_calibrator,
    liquidity_bucket_from_row,
)


def summarize_conformal_slice(
    y_true_bps: np.ndarray,
    outputs: list[ValuationOutput],
    y_true_dirty_price: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Compute sample count, empirical coverage, mean spread/price width, price MAE, and shift rate."""
    n = len(outputs)
    if n == 0:
        return {
            "n": 0,
            "spread_mae_bps": float("nan"),
            "spread_rmse_bps": float("nan"),
            "price_mae": float("nan"),
            "cov_80": float("nan"),
            "cov_90": float("nan"),
            "cov_95": float("nan"),
            "width_80_bps": float("nan"),
            "width_90_bps": float("nan"),
            "width_95_bps": float("nan"),
            "price_width_95": float("nan"),
            "shift_flag_rate": float("nan"),
        }
    pred_bps = np.array([o.predicted_spread_bps for o in outputs], dtype=float)
    s_err = pred_bps - np.asarray(y_true_bps, dtype=float)
    p_mae = (
        float(np.mean(np.abs(np.array([o.point_dirty_price for o in outputs]) - y_true_dirty_price)))
        if y_true_dirty_price is not None and len(y_true_dirty_price) == n
        else float("nan")
    )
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
        "spread_mae_bps": round(float(np.mean(np.abs(s_err))), 2),
        "spread_rmse_bps": round(float(np.sqrt(np.mean(s_err * s_err))), 2),
        "price_mae": round(p_mae, 4) if np.isfinite(p_mae) else float("nan"),
        "cov_80": round(c80, 4),
        "cov_90": round(c90, 4),
        "cov_95": round(c95, 4),
        "width_80_bps": round(w80, 2),
        "width_90_bps": round(w90, 2),
        "width_95_bps": round(w95, 2),
        "price_width_95": round(pw95, 4),
        "shift_flag_rate": round(s_rate, 4),
    }


def subgroup_breakdown(
    y_true_bps: np.ndarray,
    y_true_price: np.ndarray,
    outputs: list[ValuationOutput],
    group_labels: list[str],
    ordered_keys: tuple[str, ...] | None = None,
) -> dict[str, dict[str, float | int]]:
    """Aggregate conformal & point metrics by a categorical subgroup label."""
    keys = list(ordered_keys) if ordered_keys is not None else sorted(set(group_labels))
    res: dict[str, dict[str, float | int]] = {}
    for k in keys:
        idx = [i for i, g in enumerate(group_labels) if g == k]
        if not idx:
            continue
        res[k] = summarize_conformal_slice(
            y_true_bps[idx],
            [outputs[i] for i in idx],
            y_true_price[idx],
        )
    return res


def render_calibration_svg(
    series: dict[str, list[tuple[float, float]]],
    out_path: str | Path,
    title: str = "Conformal Calibration Curve (SYNTHETIC)",
) -> Path:
    """Render a lightweight pure-Python SVG calibration plot (target vs. empirical coverage)."""
    width, height = 560, 400
    pad_l, pad_r, pad_t, pad_b = 65, 25, 45, 55
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def x_px(val: float) -> float:
        return pad_l + ((val - 0.70) / 0.30) * plot_w

    def y_px(val: float) -> float:
        return pad_t + (1.0 - (val - 0.20) / 0.80) * plot_h

    colors = {
        "Static (Normal)": "#1f77b4",
        "Static (Stress)": "#d62728",
        "Adaptive (Normal)": "#2ca02c",
        "Adaptive (Stress)": "#ff7f0e",
    }

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width / 2:.1f}" y="24" text-anchor="middle" font-family="sans-serif" font-size="14" font-weight="bold" fill="#222">{title}</text>',
    ]

    # Grid & axes
    for x_t in (0.75, 0.80, 0.85, 0.90, 0.95, 1.00):
        px = x_px(x_t)
        parts.append(f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{pad_t + plot_h}" stroke="#eeeeee" stroke-width="1"/>')
        parts.append(f'<text x="{px:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#555">{int(round(x_t * 100))}%</text>')
    for y_t in (0.20, 0.40, 0.60, 0.80, 0.90, 0.95, 1.00):
        py = y_px(y_t)
        parts.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + plot_w}" y2="{py:.1f}" stroke="#eeeeee" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{py + 3:.1f}" text-anchor="end" font-family="sans-serif" font-size="10" fill="#555">{int(round(y_t * 100))}%</text>')

    parts.append(f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#333" stroke-width="1.2"/>')
    parts.append(f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 12}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#333">Target Coverage Level</text>')
    parts.append(f'<text x="18" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#333" transform="rotate(-90 18 {pad_t + plot_h / 2:.1f})">Empirical Coverage</text>')

    # Ideal diagonal y = x over [0.75, 0.98]
    parts.append(
        f'<line x1="{x_px(0.75):.1f}" y1="{y_px(0.75):.1f}" x2="{x_px(0.98):.1f}" y2="{y_px(0.98):.1f}" '
        'stroke="#666666" stroke-dasharray="5,4" stroke-width="1.5"/>'
    )

    legend_y = pad_t + 16
    for label, pts in series.items():
        if not pts:
            continue
        col = colors.get(label, "#444444")
        pts_sorted = sorted(pts, key=lambda p: p[0])
        poly = " ".join(f"{x_px(x):.1f},{y_px(y):.1f}" for x, y in pts_sorted)
        parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.2" points="{poly}"/>')
        for x, y in pts_sorted:
            parts.append(f'<circle cx="{x_px(x):.1f}" cy="{y_px(y):.1f}" r="3.5" fill="{col}"/>')
        lx = pad_l + 14
        parts.append(f'<line x1="{lx}" y1="{legend_y - 3}" x2="{lx + 16}" y2="{legend_y - 3}" stroke="{col}" stroke-width="2.5"/>')
        parts.append(f'<text x="{lx + 22}" y="{legend_y}" font-family="sans-serif" font-size="10.5" fill="#222">{label}</text>')
        legend_y += 16

    parts.append("</svg>")
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return target


def evaluate_synthetic_pipeline(
    ds: SyntheticDataset,
    seed: int = 42,
    adaptive_config: AdaptiveConfig | None = None,
    include_subgroups: bool = False,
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
    y_true_price = np.array(
        [price_bond(bond_ref_to_terms(b), d, c, spread=float(y) / 10_000.0).dirty_price for b, d, c, y in zip(test_bonds, test_dates, test_curves, y_te)],
        dtype=float,
    )
    yhat_te = lgbm_model.predict(x_te)

    outs_static = build_valuation_outputs(test_bonds, test_dates, test_curves, x_te, yhat_te, cal)
    outs_adapt = build_valuation_outputs_point_in_time(
        test_bonds, test_dates, test_curves, x_te, yhat_te, lgbm_model, cal, store, solved, adaptive=True, config=cfg
    )

    normal_idx = [i for i, d in enumerate(test_dates) if d not in stress_dates]
    stress_idx = [i for i, d in enumerate(test_dates) if d in stress_dates]
    illiquid_idx = [i for i, tc in enumerate(meta_te["trade_count_all"]) if int(tc) <= 4]

    req_df = ds.request_truth_df.copy()
    req_df["val_date_obj"] = req_df["valuation_date"].map(date.fromisoformat)
    req_df = req_df[req_df["val_date_obj"] > splits.cal_end].reset_index(drop=True)
    reqs = [ValuationRequest(bond_id=str(r["bond_id"]), valuation_date=r["val_date_obj"]) for _, r in req_df.iterrows()]
    x_req, valid_reqs = store.build_matrix_for_requests(reqs)

    cold_static_summary = summarize_conformal_slice(np.zeros(0), [])
    cold_adapt_summary = summarize_conformal_slice(np.zeros(0), [])
    if len(x_req):
        y_req = req_df["true_spread_decimal"].to_numpy() * 10_000.0
        y_req_price = req_df["true_dirty_price"].to_numpy()
        yhat_req = lgbm_model.predict(x_req)
        rb = [bonds_by_id[r.bond_id] for r in valid_reqs]
        rd = [r.valuation_date for r in valid_reqs]
        rc = [get_curve_as_of(ds.curves_by_date, sorted_curve_dates, d) for d in rd]
        r_static = build_valuation_outputs(rb, rd, rc, x_req, yhat_req, cal)
        r_adapt = build_valuation_outputs_point_in_time(
            rb, rd, rc, x_req, yhat_req, lgbm_model, cal, store, solved, adaptive=True, config=cfg
        )
        cold_idx = [i for i in range(len(valid_reqs)) if float(x_req.iloc[i]["is_cold_start"]) > 0.5]
        cold_static_summary = summarize_conformal_slice(y_req[cold_idx], [r_static[i] for i in cold_idx], y_req_price[cold_idx])
        cold_adapt_summary = summarize_conformal_slice(y_req[cold_idx], [r_adapt[i] for i in cold_idx], y_req_price[cold_idx])

    result: dict[str, Any] = {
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
            "overall": summarize_conformal_slice(y_te, outs_static, y_true_price),
            "normal": summarize_conformal_slice(y_te[normal_idx], [outs_static[i] for i in normal_idx], y_true_price[normal_idx]),
            "stress": summarize_conformal_slice(y_te[stress_idx], [outs_static[i] for i in stress_idx], y_true_price[stress_idx]),
            "illiquid": summarize_conformal_slice(y_te[illiquid_idx], [outs_static[i] for i in illiquid_idx], y_true_price[illiquid_idx]),
            "cold_start": cold_static_summary,
        },
        "conformal_adaptive": {
            "overall": summarize_conformal_slice(y_te, outs_adapt, y_true_price),
            "normal": summarize_conformal_slice(y_te[normal_idx], [outs_adapt[i] for i in normal_idx], y_true_price[normal_idx]),
            "stress": summarize_conformal_slice(y_te[stress_idx], [outs_adapt[i] for i in stress_idx], y_true_price[stress_idx]),
            "illiquid": summarize_conformal_slice(y_te[illiquid_idx], [outs_adapt[i] for i in illiquid_idx], y_true_price[illiquid_idx]),
            "cold_start": cold_adapt_summary,
        },
    }

    if include_subgroups:
        ratings = [str(r) for r in meta_te["rating"]]
        liq_labels = [liquidity_bucket_from_row(x_te.iloc[i]) for i in range(len(x_te))]
        result["by_rating_static"] = subgroup_breakdown(y_te, y_true_price, outs_static, ratings, tuple(list(RATING_ORDER) + ["UNKNOWN"]))
        result["by_rating_adaptive"] = subgroup_breakdown(y_te, y_true_price, outs_adapt, ratings, tuple(list(RATING_ORDER) + ["UNKNOWN"]))
        result["by_liquidity_static"] = subgroup_breakdown(y_te, y_true_price, outs_static, liq_labels, ("liquid", "moderate", "illiquid_or_cold"))
        result["by_liquidity_adaptive"] = subgroup_breakdown(y_te, y_true_price, outs_adapt, liq_labels, ("liquid", "moderate", "illiquid_or_cold"))

    return result


def benchmark_latency_and_throughput(seed: int = 42) -> dict[str, Any]:
    """Measure per-bond p50/p95/p99 latency and 1x (100) vs 10x (1000) batch throughput."""
    ds = generate_synthetic_dataset(seed=seed, n_bonds=200, n_business_days=300, stress_days=40, n_requests=100)
    bonds_by_id = {b.bond_id: b for b in ds.bonds}
    solved = solve_historical_trade_spreads(bonds_by_id, ds.trades, ds.curves_by_date)
    splits = time_ordered_split(solved)
    store = PointInTimeFeatureStore(bonds_by_id, ds.curves_by_date, solved)
    sorted_curve_dates = sorted(ds.curves_by_date.keys())

    x_tr, y_tr, _ = store.build_matrix_for_trades(splits.train_trades)
    x_sc, y_sc, _ = store.build_matrix_for_trades(splits.scale_trades)
    x_ca, y_ca, _ = store.build_matrix_for_trades(splits.cal_trades)
    model = MonotonicLightGBMModel(seed=seed).fit(x_tr, y_tr)
    cal = fit_conformal_calibrator(
        x_tr, x_sc, y_sc, model.predict(x_sc), x_ca, y_ca, model.predict(x_ca), scale_end=splits.scale_end
    )

    val_date = max(ds.curves_by_date.keys())
    curve = get_curve_as_of(ds.curves_by_date, sorted_curve_dates, val_date)
    assert curve is not None

    # 1. Per-request latency (feature build + LightGBM predict + conformal + bond pricing) over 100 single requests
    latencies_ms: list[float] = []
    for i in range(100):
        b = ds.bonds[i % len(ds.bonds)]
        req = ValuationRequest(bond_id=b.bond_id, valuation_date=val_date)
        t0 = time.perf_counter()
        x_one, _ = store.build_matrix_for_requests([req])
        yhat_one = model.predict(x_one)
        _ = build_valuation_outputs([b], [val_date], [curve], x_one, yhat_one, cal)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2. Batch throughput at 1x (100 bonds) and 10x (1000 bonds)
    throughput: dict[str, dict[str, float]] = {}
    for label, n_batch in (("1x_100", 100), ("10x_1000", 1000)):
        batch_bonds = [ds.bonds[i % len(ds.bonds)] for i in range(n_batch)]
        batch_reqs = [ValuationRequest(bond_id=b.bond_id, valuation_date=val_date) for b in batch_bonds]
        batch_dates = [val_date] * n_batch
        batch_curves = [curve] * n_batch

        t0 = time.perf_counter()
        x_b, _ = store.build_matrix_for_requests(batch_reqs)
        yhat_b = model.predict(x_b)
        _ = build_valuation_outputs_point_in_time(
            batch_bonds, batch_dates, batch_curves, x_b, yhat_b, model, cal, store, solved, adaptive=True
        )
        elapsed_s = time.perf_counter() - t0
        throughput[label] = {
            "n_bonds": n_batch,
            "elapsed_seconds": round(elapsed_s, 4),
            "bonds_per_second": round(n_batch / elapsed_s, 2),
        }

    lat_arr = np.asarray(latencies_ms, dtype=float)
    return {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
        },
        "single_request_latency_ms": {
            "n": len(lat_arr),
            "p50": round(float(np.percentile(lat_arr, 50)), 3),
            "p95": round(float(np.percentile(lat_arr, 95)), 3),
            "p99": round(float(np.percentile(lat_arr, 99)), 3),
            "mean": round(float(np.mean(lat_arr)), 3),
        },
        "batch_throughput": throughput,
    }

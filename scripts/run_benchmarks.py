"""Phase 7 comprehensive benchmark runner (kept separate from `make run`).

Outputs:
- Subgroup accuracy & coverage by rating and liquidity (static vs. adaptive)
- Pure-Python SVG calibration plot -> outputs/calibration_plot.svg
- Single-bond p50/p95/p99 latency and 1x/10x throughput -> outputs/phase7_benchmarks.json
"""

from __future__ import annotations

import json
from pathlib import Path

from valuation.evaluate import (
    benchmark_latency_and_throughput,
    evaluate_synthetic_pipeline,
    render_calibration_svg,
)
from valuation.synthetic import generate_synthetic_dataset


def main() -> None:
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = generate_synthetic_dataset(seed=42, n_bonds=200, n_business_days=504, stress_days=60, n_requests=180)
    eval_res = evaluate_synthetic_pipeline(ds, seed=42, include_subgroups=True)
    bench_res = benchmark_latency_and_throughput(seed=42)

    svg_series = {
        "Static (Normal)": [
            (0.80, float(eval_res["conformal_static"]["normal"]["cov_80"])),
            (0.90, float(eval_res["conformal_static"]["normal"]["cov_90"])),
            (0.95, float(eval_res["conformal_static"]["normal"]["cov_95"])),
        ],
        "Static (Stress)": [
            (0.80, float(eval_res["conformal_static"]["stress"]["cov_80"])),
            (0.90, float(eval_res["conformal_static"]["stress"]["cov_90"])),
            (0.95, float(eval_res["conformal_static"]["stress"]["cov_95"])),
        ],
        "Adaptive (Normal)": [
            (0.80, float(eval_res["conformal_adaptive"]["normal"]["cov_80"])),
            (0.90, float(eval_res["conformal_adaptive"]["normal"]["cov_90"])),
            (0.95, float(eval_res["conformal_adaptive"]["normal"]["cov_95"])),
        ],
        "Adaptive (Stress)": [
            (0.80, float(eval_res["conformal_adaptive"]["stress"]["cov_80"])),
            (0.90, float(eval_res["conformal_adaptive"]["stress"]["cov_90"])),
            (0.95, float(eval_res["conformal_adaptive"]["stress"]["cov_95"])),
        ],
    }
    svg_path = render_calibration_svg(svg_series, out_dir / "calibration_plot.svg")

    payload = {
        "is_synthetic": True,
        "data_assumptions": {
            "n_bonds": 200,
            "n_business_days": 504,
            "stress_days": 60,
            "splits": eval_res["splits"],
            "note": "All figures are on seeded synthetic data; MARKET_SHIFT_DETECTED triggers on ~20.9% of normal cases across 5 seeds vs 4.6% on tuning seeds (101, 102) without retuning.",
        },
        "evaluation": eval_res,
        "benchmarks": bench_res,
        "calibration_svg": str(svg_path),
    }
    json_path = out_dir / "phase7_benchmarks.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("=== Phase 7 Evaluation (SYNTHETIC, seed=42) ===")
    for mode in ("conformal_static", "conformal_adaptive"):
        print(f"\n[{mode}]")
        for sl in ("normal", "stress", "illiquid", "cold_start", "overall"):
            m = eval_res[mode][sl]
            print(
                f"  {sl:<10} (n={m['n']:<3}) | MAE={m['spread_mae_bps']} bps | PriceMAE={m['price_mae']} | "
                f"Cov 80/90/95={m['cov_80']:.1%}/{m['cov_90']:.1%}/{m['cov_95']:.1%} | "
                f"W95={m['width_95_bps']} bps | Shift={m['shift_flag_rate']:.1%}"
            )

    print("\n[By Rating (Adaptive vs Static 95% Coverage)]")
    for rtg, m_ad in eval_res["by_rating_adaptive"].items():
        m_st = eval_res["by_rating_static"][rtg]
        print(
            f"  {rtg:<8} (n={m_ad['n']:<3}) | MAE={m_ad['spread_mae_bps']:>5} bps | "
            f"Static 95%Cov={m_st['cov_95']:.1%} (W95={m_st['width_95_bps']}) | "
            f"Adaptive 95%Cov={m_ad['cov_95']:.1%} (W95={m_ad['width_95_bps']})"
        )

    print("\n[By Liquidity (Adaptive vs Static 95% Coverage)]")
    for liq, m_ad in eval_res["by_liquidity_adaptive"].items():
        m_st = eval_res["by_liquidity_static"][liq]
        print(
            f"  {liq:<16} (n={m_ad['n']:<3}) | MAE={m_ad['spread_mae_bps']:>5} bps | "
            f"Static 95%Cov={m_st['cov_95']:.1%} (W95={m_st['width_95_bps']}) | "
            f"Adaptive 95%Cov={m_ad['cov_95']:.1%} (W95={m_ad['width_95_bps']})"
        )

    lat = bench_res["single_request_latency_ms"]
    tp1 = bench_res["batch_throughput"]["1x_100"]
    tp10 = bench_res["batch_throughput"]["10x_1000"]
    print("\n=== Hardware & Performance Benchmarks ===")
    print(f"Environment: {bench_res['environment']}")
    print(f"Single-bond latency (n={lat['n']}): p50={lat['p50']} ms | p95={lat['p95']} ms | p99={lat['p99']} ms")
    print(
        f"Throughput: 1x (100 bonds)={tp1['elapsed_seconds']}s ({tp1['bonds_per_second']} bonds/s) | "
        f"10x (1000 bonds)={tp10['elapsed_seconds']}s ({tp10['bonds_per_second']} bonds/s)"
    )
    print(f"Wrote SVG calibration plot -> {svg_path}")
    print(f"Wrote JSON report -> {json_path}")


if __name__ == "__main__":
    main()

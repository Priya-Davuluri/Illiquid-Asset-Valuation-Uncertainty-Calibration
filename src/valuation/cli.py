"""Command-line interface for the illiquid bond valuation engine."""

from __future__ import annotations

import argparse
import json
import pickle
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from pydantic import ValidationError

from valuation import __version__
from valuation.adapters import (
    ColumnMapping,
    _parse_bool,
    _sanitize_row,
    load_bonds,
    load_curves,
    load_trades,
    load_valuation_requests,
    read_records,
    write_outputs,
    write_rejects,
)
from valuation.evaluate import evaluate_synthetic_pipeline
from valuation.features import (
    PointInTimeFeatureStore,
    get_curve_as_of,
    solve_historical_trade_spreads,
)
from valuation.model import MonotonicLightGBMModel, time_ordered_split
from valuation.pricing import PricingDomainError, UnsupportedInstrumentError
from valuation.schemas import BondReference, RejectRecord, ValuationRequest
from valuation.synthetic import generate_synthetic_dataset, save_synthetic_dataset
from valuation.uncertainty import (
    AdaptiveConfig,
    ConformalCalibrationArtifact,
    build_valuation_outputs_point_in_time,
    fit_conformal_calibrator,
)


@dataclass
class ModelBundle:
    """Serialized point predictor, conformal calibrator, and chronological split metadata."""

    point_model: MonotonicLightGBMModel
    calibrator: ConformalCalibrationArtifact
    train_end: date
    scale_end: date
    cal_end: date
    seed: int
    is_synthetic: bool = True


def _load_mapping(mapping_file: str | None) -> ColumnMapping:
    if not mapping_file:
        return ColumnMapping()
    raw = json.loads(Path(mapping_file).read_text(encoding="utf-8"))
    return ColumnMapping(
        bonds=dict(raw.get("bonds", {})),
        curves=dict(raw.get("curves", {})),
        trades=dict(raw.get("trades", {})),
        requests=dict(raw.get("requests", {})),
    )


def _cmd_generate(args: argparse.Namespace) -> int:
    ds = generate_synthetic_dataset(
        seed=args.seed,
        n_bonds=args.n_bonds,
        n_business_days=args.n_days,
        stress_days=args.stress_days,
        n_requests=args.n_requests,
    )
    paths = save_synthetic_dataset(ds, args.output_dir, include_truth=args.include_truth)
    print(f"Generated synthetic dataset (seed={args.seed}) in {args.output_dir}:")
    for k, p in paths.items():
        print(f"  {k}: {p}")
    return 0


def train_and_save_bundle(
    bonds_path: Path,
    curves_path: Path,
    trades_path: Path,
    model_out: Path,
    seed: int = 42,
    mapping: ColumnMapping | None = None,
) -> tuple[ModelBundle, list[RejectRecord]]:
    """Load data, train monotonic LightGBM + conformal calibrator, and persist bundle."""
    bonds, b_rej = load_bonds(bonds_path, mapping=mapping)
    curves_by_date, c_rej = load_curves(curves_path, mapping=mapping)
    trades, t_rej = load_trades(trades_path, mapping=mapping)
    all_rejects = [*b_rej, *c_rej, *t_rej]

    bonds_by_id = {b.bond_id: b for b in bonds}
    solved = solve_historical_trade_spreads(bonds_by_id, trades, curves_by_date)
    splits = time_ordered_split(solved)
    store = PointInTimeFeatureStore(bonds_by_id, curves_by_date, solved)

    x_tr, y_tr, _ = store.build_matrix_for_trades(splits.train_trades)
    x_sc, y_sc, _ = store.build_matrix_for_trades(splits.scale_trades)
    x_ca, y_ca, _ = store.build_matrix_for_trades(splits.cal_trades)

    point_model = MonotonicLightGBMModel(seed=seed).fit(x_tr, y_tr)
    calibrator = fit_conformal_calibrator(
        x_train=x_tr,
        x_scale=x_sc,
        y_scale_bps=y_sc,
        yhat_scale_bps=point_model.predict(x_sc),
        x_cal=x_ca,
        y_cal_bps=y_ca,
        yhat_cal_bps=point_model.predict(x_ca),
        scale_end=splits.scale_end,
    )

    bundle = ModelBundle(
        point_model=point_model,
        calibrator=calibrator,
        train_end=splits.train_end,
        scale_end=splits.scale_end,
        cal_end=splits.cal_end,
        seed=seed,
        is_synthetic=True,
    )
    model_out.parent.mkdir(parents=True, exist_ok=True)
    with model_out.open("wb") as fh:
        pickle.dump(bundle, fh)
    return bundle, all_rejects


def _cmd_train(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    bonds_p = Path(args.bonds) if args.bonds else data_dir / "bonds.csv"
    curves_p = Path(args.curves) if args.curves else data_dir / "curves.csv"
    trades_p = Path(args.trades) if args.trades else data_dir / "trades.csv"
    mapping = _load_mapping(args.mapping_file)

    t0 = time.perf_counter()
    bundle, rejects = train_and_save_bundle(
        bonds_path=bonds_p,
        curves_path=curves_p,
        trades_path=trades_p,
        model_out=Path(args.model_out),
        seed=args.seed,
        mapping=mapping,
    )
    dt = time.perf_counter() - t0
    print(
        f"Trained ModelBundle in {dt:.3f}s -> {args.model_out} "
        f"(cal_n={bundle.calibrator.n_calibration}, rejects={len(rejects)})"
    )
    return 0


def run_predict_pipeline(
    input_path: Path,
    output_path: Path,
    model_path: Path,
    bonds_path: Path | None,
    curves_path: Path,
    trades_path: Path,
    rejects_path: Path,
    adaptive: bool = True,
    mapping: ColumnMapping | None = None,
) -> tuple[int, int]:
    """Price valid requests from CSV/JSON and write valid outputs + rejects."""
    with model_path.open("rb") as fh:
        bundle: ModelBundle = pickle.load(fh)

    curves_by_date, c_rej = load_curves(curves_path, mapping=mapping)
    trades, t_rej = load_trades(trades_path, mapping=mapping)
    rejects: list[RejectRecord] = [*c_rej, *t_rej]

    bonds_by_id: dict[str, BondReference] = {}
    if bonds_path is not None and bonds_path.exists():
        bonds, b_rej = load_bonds(bonds_path, mapping=mapping)
        rejects.extend(b_rej)
        bonds_by_id = {b.bond_id: b for b in bonds}

    raw_rows = read_records(input_path)
    if not raw_rows:
        write_outputs(output_path, [])
        write_rejects(rejects_path, rejects)
        return 0, len(rejects)

    # Detect inline bond term-sheet columns if no separate bonds file was provided or bond_id is missing.
    reqs: list[ValuationRequest] = []
    req_map = mapping.requests if mapping else {}
    bond_map = mapping.bonds if mapping else {}
    sample_cols = {req_map.get(k, bond_map.get(k, k)) for k in raw_rows[0].keys()}
    has_inline_terms = {"issue_date", "maturity_date", "coupon_rate"}.issubset(sample_cols)

    if has_inline_terms and bonds_path is None:
        combined_map = {**req_map, **bond_map}
        for idx, raw in enumerate(raw_rows):
            mapped = _sanitize_row(raw, combined_map)
            if "rating" in mapped:
                mapped["raw_rating"] = None if mapped["rating"] is None else str(mapped["rating"])
            if "is_callable" in mapped:
                mapped["is_callable"] = _parse_bool(mapped["is_callable"])
            if "eom" in mapped and mapped["eom"] is not None:
                mapped["eom"] = _parse_bool(mapped["eom"])
            try:
                bond = BondReference.model_validate(mapped)
                req = ValuationRequest.model_validate(mapped)
            except ValidationError as exc:
                rejects.append(
                    RejectRecord(
                        row_index=idx,
                        entity_type="inline_request",
                        record_id=None if mapped.get("bond_id") is None else str(mapped.get("bond_id")),
                        reason="; ".join(e["msg"] for e in exc.errors()),
                        raw_data={str(k): (None if v is None else str(v)) for k, v in raw.items()},
                    )
                )
                continue
            bonds_by_id[bond.bond_id] = bond
            reqs.append(req)
    else:
        parsed_reqs, req_rej = load_valuation_requests(input_path, mapping=mapping)
        rejects.extend(req_rej)
        reqs = parsed_reqs

    solved = solve_historical_trade_spreads(bonds_by_id, trades, curves_by_date)
    store = PointInTimeFeatureStore(bonds_by_id, curves_by_date, solved)
    sorted_curve_dates = sorted(curves_by_date.keys())

    valid_bonds: list[BondReference] = []
    valid_dates: list[date] = []
    valid_curves = []
    valid_reqs: list[ValuationRequest] = []

    for idx, req in enumerate(reqs):
        bond = bonds_by_id.get(req.bond_id)
        if bond is None:
            rejects.append(
                RejectRecord(
                    row_index=idx,
                    entity_type="valuation_request",
                    record_id=req.bond_id,
                    reason=f"UNKNOWN_BOND_ID: {req.bond_id!r} not found in reference data.",
                    raw_data={"bond_id": req.bond_id, "valuation_date": req.valuation_date.isoformat()},
                )
            )
            continue
        curve = get_curve_as_of(curves_by_date, sorted_curve_dates, req.valuation_date)
        if curve is None:
            rejects.append(
                RejectRecord(
                    row_index=idx,
                    entity_type="valuation_request",
                    record_id=req.bond_id,
                    reason=f"MISSING_CURVE: no zero curve on or before {req.valuation_date}.",
                    raw_data={"bond_id": req.bond_id, "valuation_date": req.valuation_date.isoformat()},
                )
            )
            continue
        if bond.maturity_date <= req.valuation_date:
            rejects.append(
                RejectRecord(
                    row_index=idx,
                    entity_type="valuation_request",
                    record_id=req.bond_id,
                    reason=f"MATURED_BOND: maturity_date {bond.maturity_date} <= valuation_date {req.valuation_date}.",
                    raw_data={"bond_id": req.bond_id, "valuation_date": req.valuation_date.isoformat()},
                )
            )
            continue
        valid_bonds.append(bond)
        valid_dates.append(req.valuation_date)
        valid_curves.append(curve)
        valid_reqs.append(req)

    if not valid_reqs:
        write_outputs(output_path, [])
        write_rejects(rejects_path, rejects)
        return 0, len(rejects)

    x_req, _ = store.build_matrix_for_requests(valid_reqs)
    yhat_bps = bundle.point_model.predict(x_req)

    try:
        outputs = build_valuation_outputs_point_in_time(
            bonds=valid_bonds,
            valuation_dates=valid_dates,
            curves=valid_curves,
            x_features=x_req,
            yhat_spread_bps=yhat_bps,
            point_model=bundle.point_model,
            calibrator=bundle.calibrator,
            store=store,
            solved_trades=solved,
            adaptive=adaptive,
            config=AdaptiveConfig(),
            is_synthetic=bundle.is_synthetic,
        )
    except (PricingDomainError, UnsupportedInstrumentError) as exc:
        rejects.append(
            RejectRecord(
                row_index=-1,
                entity_type="batch_pricing",
                record_id=None,
                reason=str(exc),
                raw_data={},
            )
        )
        outputs = []

    write_outputs(output_path, outputs)
    write_rejects(rejects_path, rejects)
    return len(outputs), len(rejects)


def _cmd_predict(args: argparse.Namespace) -> int:
    out_p = Path(args.output)
    rejects_p = Path(args.rejects) if args.rejects else out_p.with_name(f"{out_p.stem}_rejects.json")
    default_sample = Path("data/sample")
    bonds_p = Path(args.bonds) if args.bonds else (default_sample / "bonds.csv" if (default_sample / "bonds.csv").exists() else None)
    curves_p = Path(args.curves) if args.curves else default_sample / "curves.csv"
    trades_p = Path(args.trades) if args.trades else default_sample / "trades.csv"
    mapping = _load_mapping(args.mapping_file)

    n_priced, n_rej = run_predict_pipeline(
        input_path=Path(args.input),
        output_path=out_p,
        model_path=Path(args.model),
        bonds_path=bonds_p,
        curves_path=curves_p,
        trades_path=trades_p,
        rejects_path=rejects_p,
        adaptive=args.adaptive,
        mapping=mapping,
    )
    print(f"Priced {n_priced} instruments -> {out_p} (rejected={n_rej} -> {rejects_p})")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    ds = generate_synthetic_dataset(
        seed=args.seed,
        n_bonds=args.n_bonds,
        n_business_days=args.n_days,
        stress_days=args.stress_days,
        n_requests=args.n_requests,
    )
    summary = evaluate_synthetic_pipeline(ds, seed=args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"SYNTHETIC Evaluation Summary (seed={args.seed}, splits={summary['splits']}):")
    for m_name, m_res in summary["models"].items():
        ov = m_res["overall"]
        st_m = m_res["stress"]
        print(
            f"  Model {m_name:<20} | fit={m_res['fit_seconds']:.3f}s | "
            f"Overall MAE/RMSE={ov['mae_bps']:.2f}/{ov['rmse_bps']:.2f} bps | "
            f"Stress MAE={st_m['mae_bps']:.2f} bps"
        )
    for mode_key in ("conformal_static", "conformal_adaptive"):
        print(f"  {mode_key}:")
        for sl in ("normal", "stress", "illiquid", "cold_start", "overall"):
            s = summary[mode_key][sl]
            print(
                f"    {sl:<10} (n={s['n']:<3}) | Cov80/90/95={s['cov_80']:.1%}/{s['cov_90']:.1%}/{s['cov_95']:.1%} | "
                f"W95={s['width_95_bps']:.1f} bps | ShiftFlag={s['shift_flag_rate']:.1%}"
            )
    print(f"Wrote evaluation summary -> {summary_path}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    t_total = time.perf_counter()
    print(f"yubi-illiquid-valuation v{__version__} | Python {platform.python_version()} ({platform.machine()})")
    print("NOTE: All evaluation data and outputs in demo mode are 100% SYNTHETIC.")

    # 1. Quick invariant test suite
    print("[1/5] Running quick invariant checks...")
    inv_cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "tests/invariants/test_pricing_invariants.py",
        "tests/invariants/test_model_invariants.py",
        "tests/invariants/test_synthetic_invariants.py",
    ]
    res = subprocess.run(inv_cmd, check=False)
    if res.returncode != 0:
        return res.returncode

    out_dir = Path(args.output_dir)
    demo_data_dir = out_dir / "demo_data"
    model_path = out_dir / "model_bundle.pkl"
    preds_path = out_dir / "predictions.csv"
    rejects_path = out_dir / "rejects.json"

    # 2. Generate synthetic sample dataset
    print("[2/5] Generating seeded synthetic evaluation dataset...")
    ds = generate_synthetic_dataset(seed=2026, n_bonds=80, n_business_days=300, stress_days=40, n_requests=40)
    paths = save_synthetic_dataset(ds, demo_data_dir, include_truth=False)

    # 3. Train spread + conformal bundle
    print("[3/5] Training monotonic LightGBM + normalized split conformal calibrator...")
    bundle, tr_rej = train_and_save_bundle(
        bonds_path=paths["bonds"],
        curves_path=paths["curves"],
        trades_path=paths["trades"],
        model_out=model_path,
        seed=2026,
    )

    # 4. Predict with point-in-time adaptive calibration + market shift detection
    print("[4/5] Running point-in-time predictions & uncertainty intervals...")
    n_priced, n_rej = run_predict_pipeline(
        input_path=paths["requests"],
        output_path=preds_path,
        model_path=model_path,
        bonds_path=paths["bonds"],
        curves_path=paths["curves"],
        trades_path=paths["trades"],
        rejects_path=rejects_path,
        adaptive=True,
    )
    print(f"  Priced {n_priced} bonds (train rejects={len(tr_rej)}, predict rejects={n_rej}) -> {preds_path}")

    # 5. Evaluate and print summary
    print("[5/5] Evaluating baselines, LightGBM, static vs. adaptive conformal coverage...")
    summary = evaluate_synthetic_pipeline(ds, seed=2026)
    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lgb_ov = summary["models"]["monotonic_lightgbm"]["overall"]
    med_ov = summary["models"]["rating_tenor_median"]["overall"]
    st_cov = summary["conformal_static"]["stress"]
    ad_cov = summary["conformal_adaptive"]["stress"]
    nm_cov = summary["conformal_adaptive"]["normal"]
    print(
        f"Demo Summary (SYNTHETIC, seed=2026) | LightGBM MAE={lgb_ov['mae_bps']:.2f} bps vs Median={med_ov['mae_bps']:.2f} bps | "
        f"Adaptive Normal 95%Cov={nm_cov['cov_95']:.1%} (n={nm_cov['n']}) | "
        f"Stress 95%Cov Static={st_cov['cov_95']:.1%} -> Adaptive={ad_cov['cov_95']:.1%} (n={ad_cov['n']})"
    )
    print(f"Completed offline end-to-end demo in {time.perf_counter() - t_total:.2f}s (cal_n={bundle.calibrator.n_calibration}).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="valuation",
        description="Illiquid Fixed-Income Asset Valuation & Uncertainty Calibration CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo_p = subparsers.add_parser("demo", help="Run offline end-to-end demo pipeline + quick invariants")
    demo_p.add_argument("--output-dir", default="outputs", help="Output directory for demo artifacts")

    gen_p = subparsers.add_parser("generate", help="Generate seeded synthetic dataset")
    gen_p.add_argument("--output-dir", default="outputs/generated", help="Output directory")
    gen_p.add_argument("--seed", type=int, default=2026)
    gen_p.add_argument("--n-bonds", type=int, default=80)
    gen_p.add_argument("--n-days", type=int, default=300)
    gen_p.add_argument("--stress-days", type=int, default=40)
    gen_p.add_argument("--n-requests", type=int, default=40)
    gen_p.add_argument("--include-truth", action="store_true")

    tr_p = subparsers.add_parser("train", help="Train spread model and conformal calibrator")
    tr_p.add_argument("--data-dir", default="data/sample", help="Directory with bonds.csv, curves.csv, trades.csv")
    tr_p.add_argument("--bonds", default=None)
    tr_p.add_argument("--curves", default=None)
    tr_p.add_argument("--trades", default=None)
    tr_p.add_argument("--model-out", default="outputs/model_bundle.pkl")
    tr_p.add_argument("--seed", type=int, default=42)
    tr_p.add_argument("--mapping-file", default=None)

    pred_p = subparsers.add_parser("predict", help="Price bonds from input CSV/JSON")
    pred_p.add_argument("--input", required=True, help="Input CSV/JSON file (requests or inline bonds)")
    pred_p.add_argument("--output", required=True, help="Output CSV/JSON file")
    pred_p.add_argument("--bonds", default=None)
    pred_p.add_argument("--curves", default=None)
    pred_p.add_argument("--trades", default=None)
    pred_p.add_argument("--model", default="outputs/model_bundle.pkl")
    pred_p.add_argument("--rejects", default=None)
    pred_p.add_argument("--mapping-file", default=None)
    pred_p.add_argument("--adaptive", action=argparse.BooleanOptionalAction, default=True)

    eval_p = subparsers.add_parser("evaluate", help="Run evaluation and stress benchmarks")
    eval_p.add_argument("--seed", type=int, default=42)
    eval_p.add_argument("--n-bonds", type=int, default=120)
    eval_p.add_argument("--n-days", type=int, default=300)
    eval_p.add_argument("--stress-days", type=int, default=45)
    eval_p.add_argument("--n-requests", type=int, default=60)
    eval_p.add_argument("--output-dir", default="outputs")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "demo":
        return _cmd_demo(args)
    if args.command == "generate":
        return _cmd_generate(args)
    if args.command == "train":
        return _cmd_train(args)
    if args.command == "predict":
        return _cmd_predict(args)
    if args.command == "evaluate":
        return _cmd_evaluate(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())

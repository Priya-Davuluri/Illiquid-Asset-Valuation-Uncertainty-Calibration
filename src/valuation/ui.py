"""Optional Streamlit UI for illiquid bond valuation and conformal uncertainty intervals.

Launched exclusively via `make ui` (uses Dockerfile.ui + requirements-ui.lock).
Reuses core valuation, feature, model, and conformal modules without duplicating logic.
"""

from __future__ import annotations

import json
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from valuation.adapters import ColumnMapping, load_bonds, load_curves, load_trades
from valuation.cli import ModelBundle, run_predict_pipeline, train_and_save_bundle
from valuation.features import (
    FEATURE_COLUMNS,
    PointInTimeFeatureStore,
    SolvedTrade,
    get_curve_as_of,
    solve_historical_trade_spreads,
)
from valuation.schemas import KNOWN_SECTORS, RATING_ORDER, SENIORITY_ORDER, BondReference, ValuationRequest
from valuation.ui_charts import (
    benchmark_coverage_df,
    build_batch_analytics_charts,
    build_benchmark_coverage_chart,
    build_interval_chart,
    build_market_regime_chart,
    build_price_spread_chart,
    build_rating_whatif_chart,
    build_spread_history_chart,
    compute_bond_spread_history,
    compute_market_regime_series,
    compute_price_vs_spread_curve,
    compute_rating_whatif,
    enrich_batch_with_staleness,
    explode_warning_flags,
)
from valuation.uncertainty import AdaptiveConfig, build_valuation_outputs_point_in_time

SAMPLE_DIR = Path("data/sample")
UI_MODEL_PATH = Path("/tmp/ui_model_bundle.pkl")
BENCHMARK_JSON_PATH = Path("outputs/phase7_benchmarks.json")


@st.cache_resource(show_spinner="Training valuation model on synthetic sample data...")
def load_ui_context() -> tuple[ModelBundle, dict[str, BondReference], dict, list, list[SolvedTrade], PointInTimeFeatureStore]:
    """Train/cache ModelBundle, sample universe, solved spreads, and PIT feature store once."""
    bonds_p = SAMPLE_DIR / "bonds.csv"
    curves_p = SAMPLE_DIR / "curves.csv"
    trades_p = SAMPLE_DIR / "trades.csv"

    bundle, _ = train_and_save_bundle(
        bonds_path=bonds_p,
        curves_path=curves_p,
        trades_path=trades_p,
        model_out=UI_MODEL_PATH,
        seed=42,
    )
    bonds, _ = load_bonds(bonds_p)
    curves_by_date, _ = load_curves(curves_p)
    trades, _ = load_trades(trades_p)
    bonds_by_id = {b.bond_id: b for b in bonds}
    solved = solve_historical_trade_spreads(bonds_by_id, trades, curves_by_date)
    store = PointInTimeFeatureStore(bonds_by_id, curves_by_date, solved)
    return bundle, bonds_by_id, curves_by_date, trades, solved, store


@st.cache_data(show_spinner="Computing historical market spread regime & shift flags...")
def load_regime_table(
    _curves_by_date: dict,
    _solved_trades: list[SolvedTrade],
    _bonds_by_id: dict[str, BondReference],
    _store: PointInTimeFeatureStore,
    _bundle: ModelBundle,
) -> tuple[pd.DataFrame, date | None]:
    """Cache point-in-time market spread trajectory and MARKET_SHIFT_DETECTED dates."""
    return compute_market_regime_series(
        curves_by_date=_curves_by_date,
        solved_trades=_solved_trades,
        bonds_by_id=_bonds_by_id,
        store=_store,
        point_model=_bundle.point_model,
        calibrator=_bundle.calibrator,
        scale_end=_bundle.scale_end,
        stress_days=60,
    )


def _prefill_form_state(sample_choice: str, bonds_by_id: dict[str, BondReference], max_curve_date: date) -> None:
    if st.session_state.get("_last_sample_choice") == sample_choice:
        return
    st.session_state["_last_sample_choice"] = sample_choice
    if sample_choice in bonds_by_id:
        b = bonds_by_id[sample_choice]
        st.session_state["sb_bond_id"] = b.bond_id
        st.session_state["sb_issue_date"] = b.issue_date
        st.session_state["sb_maturity_date"] = b.maturity_date
        st.session_state["sb_val_date"] = min(max_curve_date, date.fromordinal(b.maturity_date.toordinal() - 1))
        st.session_state["sb_coupon_pct"] = round(b.coupon_rate * 100.0, 4)
        st.session_state["sb_frequency"] = b.frequency
        st.session_state["sb_day_count"] = b.day_count
        st.session_state["sb_issue_size_m"] = round(b.issue_size / 1e6, 2)
        st.session_state["sb_rating"] = b.rating if b.rating in RATING_ORDER else "UNKNOWN"
        st.session_state["sb_sector"] = b.sector if b.sector in KNOWN_SECTORS else "Aerospace (Unseen)"
        st.session_state["sb_seniority"] = b.seniority if b.seniority in SENIORITY_ORDER else SENIORITY_ORDER[1]
        st.session_state["sb_is_callable"] = b.is_callable
        st.session_state["sb_call_date"] = b.call_date or date(2027, 1, 15)
        st.session_state["sb_call_price"] = float(b.call_price or 100.0)
    else:
        st.session_state["sb_bond_id"] = "UI-BOND-001"
        st.session_state["sb_issue_date"] = date(2024, 1, 15)
        st.session_state["sb_maturity_date"] = date(2029, 1, 15)
        st.session_state["sb_val_date"] = max_curve_date
        st.session_state["sb_coupon_pct"] = 6.0
        st.session_state["sb_frequency"] = 2
        st.session_state["sb_day_count"] = "30/360 US"
        st.session_state["sb_issue_size_m"] = 250.0
        st.session_state["sb_rating"] = "BBB"
        st.session_state["sb_sector"] = KNOWN_SECTORS[0]
        st.session_state["sb_seniority"] = SENIORITY_ORDER[1]
        st.session_state["sb_is_callable"] = False
        st.session_state["sb_call_date"] = date(2027, 1, 15)
        st.session_state["sb_call_price"] = 100.0


def _render_single_bond_tab(
    bundle: ModelBundle,
    bonds_by_id: dict[str, BondReference],
    curves_by_date: dict,
    sorted_curve_dates: list[date],
    trades: list,
    base_solved: list[SolvedTrade],
    base_store: PointInTimeFeatureStore,
    adaptive: bool,
) -> None:
    st.subheader("Value a Single Fixed-Income Instrument")
    max_curve_date = sorted_curve_dates[-1]
    min_curve_date = sorted_curve_dates[0]

    sample_options = ["Custom New Bond (Cold Start)"] + sorted(bonds_by_id.keys())
    selected_sample = st.selectbox(
        "Prefill form from synthetic sample bond (choose any SYN-* bond to view its historical trades)",
        options=sample_options,
        index=0,
    )
    _prefill_form_state(selected_sample, bonds_by_id, max_curve_date)

    with st.form("single_bond_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            bond_id = st.text_input("Bond ID", key="sb_bond_id")
            issue_date = st.date_input("Issue Date", key="sb_issue_date")
            maturity_date = st.date_input("Maturity Date", key="sb_maturity_date")
            valuation_date = st.date_input(
                "Valuation Date",
                min_value=min_curve_date,
                max_value=max_curve_date,
                key="sb_val_date",
            )
        with c2:
            coupon_pct = st.number_input("Coupon (%)", min_value=0.0, max_value=30.0, step=0.25, key="sb_coupon_pct")
            frequency = st.selectbox("Coupon Frequency", options=[2, 1, 4, 0], key="sb_frequency")
            day_count = st.selectbox(
                "Day Count",
                options=["30/360 US", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT ICMA"],
                key="sb_day_count",
            )
            issue_size_m = st.number_input("Issue Size ($M)", min_value=1.0, max_value=10000.0, step=25.0, key="sb_issue_size_m")
        with c3:
            rating = st.selectbox("Credit Rating", options=list(RATING_ORDER) + ["UNKNOWN"], key="sb_rating")
            sector = st.selectbox("Sector", options=list(KNOWN_SECTORS) + ["Aerospace (Unseen)"], key="sb_sector")
            seniority = st.selectbox("Seniority", options=list(SENIORITY_ORDER), key="sb_seniority")
            is_callable = st.checkbox("Callable", key="sb_is_callable")
            call_date = st.date_input("Call Date (if callable)", key="sb_call_date")
            call_price = st.number_input("Call Price (if callable)", min_value=1.0, max_value=200.0, key="sb_call_price")

        submitted = st.form_submit_button("Price Bond")

    compare_modes = st.toggle("Compare Static vs. Adaptive Intervals", value=True)

    if submitted:
        st.session_state["single_bond_active"] = {
            "bond_id": bond_id.strip(),
            "issue_date": issue_date,
            "maturity_date": maturity_date,
            "valuation_date": valuation_date,
            "coupon_pct": float(coupon_pct),
            "frequency": int(frequency),
            "day_count": day_count,
            "issue_size_m": float(issue_size_m),
            "rating": rating,
            "sector": sector,
            "seniority": seniority,
            "is_callable": bool(is_callable),
            "call_date": call_date,
            "call_price": float(call_price),
        }

    params = st.session_state.get("single_bond_active")
    if not params:
        st.info("Fill or pick a sample bond above and click **Price Bond** to inspect valuation, intervals, and sensitivity charts.")
        return

    try:
        bond = BondReference(
            bond_id=params["bond_id"],
            issue_date=params["issue_date"],
            maturity_date=params["maturity_date"],
            coupon_rate=params["coupon_pct"] / 100.0,
            frequency=params["frequency"],
            day_count=params["day_count"],
            rating=params["rating"],
            sector="Aerospace" if str(params["sector"]).startswith("Aerospace") else params["sector"],
            seniority=params["seniority"],
            issue_size=params["issue_size_m"] * 1e6,
            is_callable=params["is_callable"],
            call_date=params["call_date"] if params["is_callable"] else None,
            call_price=params["call_price"] if params["is_callable"] else None,
        )
        v_date = params["valuation_date"]
        req = ValuationRequest(bond_id=bond.bond_id, valuation_date=v_date)
        curve = get_curve_as_of(curves_by_date, sorted_curve_dates, v_date)
        if curve is None:
            raise ValueError(f"No government curve on or before {v_date}.")
        if bond.maturity_date <= v_date:
            raise ValueError(f"MATURED_BOND: maturity_date {bond.maturity_date} <= valuation_date {v_date}.")

        # Reuse cached solved spreads unless an existing sample bond's terms were modified.
        if bond.bond_id in bonds_by_id and bond != bonds_by_id[bond.bond_id]:
            bond_trades = [t for t in trades if t.bond_id == bond.bond_id]
            other_solved = [s for s in base_solved if s.bond_id != bond.bond_id]
            res_bond_solved = solve_historical_trade_spreads({bond.bond_id: bond}, bond_trades, curves_by_date)
            active_solved = sorted(other_solved + res_bond_solved, key=lambda s: (s.trade_date, s.trade_id))
            active_store = PointInTimeFeatureStore({**bonds_by_id, bond.bond_id: bond}, curves_by_date, active_solved)
        else:
            active_solved = base_solved
            active_store = base_store

        x_req = pd.DataFrame([active_store.build_row(bond, v_date)], columns=list(FEATURE_COLUMNS))
        yhat_bps = bundle.point_model.predict(x_req)

        out = build_valuation_outputs_point_in_time(
            bonds=[bond],
            valuation_dates=[v_date],
            curves=[curve],
            x_features=x_req,
            yhat_spread_bps=yhat_bps,
            point_model=bundle.point_model,
            calibrator=bundle.calibrator,
            store=active_store,
            solved_trades=active_solved,
            adaptive=adaptive,
            config=AdaptiveConfig(),
            is_synthetic=True,
        )[0]

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Clean Price", f"{out.point_clean_price:.4f}")
        m2.metric("Dirty Price", f"{out.point_dirty_price:.4f}")
        m3.metric("Accrued", f"{out.accrued_interest:.4f}")
        m4.metric("Spread (bps)", f"{out.predicted_spread_bps:.2f}")
        m5.metric("Confidence Grade", out.confidence_grade)

        st.write("**Warning Flags:**", out.warning_flags if out.warning_flags else ["NONE"])

        if compare_modes:
            out_static = (
                out
                if not adaptive
                else build_valuation_outputs_point_in_time(
                    bonds=[bond],
                    valuation_dates=[v_date],
                    curves=[curve],
                    x_features=x_req,
                    yhat_spread_bps=yhat_bps,
                    point_model=bundle.point_model,
                    calibrator=bundle.calibrator,
                    store=active_store,
                    solved_trades=active_solved,
                    adaptive=False,
                    config=AdaptiveConfig(),
                    is_synthetic=True,
                )[0]
            )
            out_adaptive = (
                out
                if adaptive
                else build_valuation_outputs_point_in_time(
                    bonds=[bond],
                    valuation_dates=[v_date],
                    curves=[curve],
                    x_features=x_req,
                    yhat_spread_bps=yhat_bps,
                    point_model=bundle.point_model,
                    calibrator=bundle.calibrator,
                    store=active_store,
                    solved_trades=active_solved,
                    adaptive=True,
                    config=AdaptiveConfig(),
                    is_synthetic=True,
                )[0]
            )
            outputs_for_chart = {"Static": out_static, "Adaptive": out_adaptive}
        else:
            mode_label = "Adaptive" if adaptive else "Static"
            outputs_for_chart = {mode_label: out}

        ch_sp, ch_pr = st.columns(2)
        with ch_sp:
            st.altair_chart(build_interval_chart(outputs_for_chart, metric="spread"), width="stretch")
        with ch_pr:
            st.altair_chart(build_interval_chart(outputs_for_chart, metric="price"), width="stretch")

        interval_rows = []
        for mode_name, mode_out in outputs_for_chart.items():
            for iv in (mode_out.interval_80, mode_out.interval_90, mode_out.interval_95):
                interval_rows.append(
                    {
                        "Mode": mode_name,
                        "Confidence": f"{int(iv.level * 100)}%",
                        "Spread Lower (bps)": iv.spread_lower_bps,
                        "Spread Upper (bps)": iv.spread_upper_bps,
                        "Spread Width (bps)": round(iv.spread_upper_bps - iv.spread_lower_bps, 2),
                        "Dirty Price Lower": iv.price_lower,
                        "Dirty Price Upper": iv.price_upper,
                        "Grade": mode_out.confidence_grade,
                    }
                )
        st.dataframe(pd.DataFrame(interval_rows), width="stretch", hide_index=True)

        st.download_button(
            "Download Single Bond JSON",
            data=json.dumps(out.model_dump(mode="json"), indent=2),
            file_name=f"{out.bond_id}_valuation.json",
            mime="application/json",
        )

        # Charts (b), (c), (d)
        hist_df = compute_bond_spread_history(active_store, bond.bond_id, v_date)
        st.markdown("#### Point-in-Time Trade History & Sensitivity")
        if hist_df.empty:
            st.info(
                f"No solved historical trades exist for `{bond.bond_id}` before `{v_date}` (cold-start instrument); "
                "inference uses peer comparable spreads and market context."
            )
        else:
            st.altair_chart(
                build_spread_history_chart(hist_df, v_date, out.predicted_spread_bps, bond.bond_id),
                width="stretch",
            )

        c_whatif, c_pcurve = st.columns(2)
        with c_whatif:
            whatif_df = compute_rating_whatif(bond, v_date, active_store, bundle.point_model)
            st.altair_chart(build_rating_whatif_chart(whatif_df), width="stretch")
            st.caption(
                "Monotonicity guarantee: worse credit ratings (`AAA` → `B`) never decrease the predicted spread "
                "(both `rating_ordinal` and cumulative rating comparable features carry `+1` constraints)."
            )
        with c_pcurve:
            pcurve_df = compute_price_vs_spread_curve(bond, v_date, curve, out)
            if not pcurve_df.empty:
                st.altair_chart(build_price_spread_chart(pcurve_df, out), width="stretch")
    except Exception as exc:
        st.error(f"Bond rejected: {exc}")


def _render_market_regime_tab(
    regime_df: pd.DataFrame,
    stress_start: date | None,
    sorted_curve_dates: list[date],
) -> None:
    st.subheader("Market Spread Regime & Shift Detection")
    if regime_df.empty or not sorted_curve_dates:
        st.info("No historical curve/trade regime data available.")
        return

    slider_date = st.select_slider(
        "Valuation Date (inspect strictly up to this date)",
        options=sorted_curve_dates,
        value=sorted_curve_dates[-1],
    )
    visible = regime_df[regime_df["date_obj"] <= slider_date]
    roll_vals = visible["rolling_median_spread_bps"].dropna()
    latest_med = f"{float(roll_vals.iloc[-1]):.1f} bps" if not roll_vals.empty else "N/A"
    n_shifts = int(visible["market_shift_detected"].sum())
    in_stress = bool(stress_start is not None and slider_date >= stress_start)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("As-of Date", slider_date.isoformat())
    k2.metric("10d Rolling Median Spread", latest_med)
    k3.metric("Synthetic Regime", "STRESS (Last 60 Biz Days)" if in_stress else "NORMAL")
    k4.metric("Shift Flagged Dates", str(n_shifts))

    st.altair_chart(build_market_regime_chart(regime_df, slider_date, stress_start), width="stretch")
    st.caption(
        "Daily median credit spreads are solved from secondary-market trades strictly against each date's curve. "
        "`MARKET_SHIFT_DETECTED` flags are evaluated by `build_valuation_outputs_point_in_time` (post-scale dates only)."
    )

    flagged = visible[visible["market_shift_detected"]].copy()
    if not flagged.empty:
        disp = flagged[["date_obj", "rolling_median_spread_bps", "daily_median_spread_bps", "trade_count"]].rename(
            columns={
                "date_obj": "Date",
                "rolling_median_spread_bps": "10d Rolling Median (bps)",
                "daily_median_spread_bps": "Daily Median (bps)",
                "trade_count": "Trades",
            }
        )
        st.dataframe(disp.tail(15), width="stretch", hide_index=True)


def _render_batch_upload_tab(
    bonds_by_id: dict[str, BondReference],
    curves_by_date: dict,
    base_solved: list[SolvedTrade],
    base_store: PointInTimeFeatureStore,
    adaptive: bool,
) -> None:
    st.subheader("Batch CSV Upload")
    st.caption(
        "Upload either valuation requests (`bond_id, valuation_date` matching sample bonds) "
        "or a self-contained bond CSV with term-sheet columns + `valuation_date`."
    )
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
    mapping_json = st.text_area(
        "Optional Column Mapping JSON (leave empty for canonical column names)",
        value="",
        height=90,
    )

    if uploaded is None:
        return

    try:
        mapping_arg = None
        if mapping_json.strip():
            raw_map = json.loads(mapping_json)
            if not isinstance(raw_map, dict):
                raise ValueError("Column mapping JSON must be an object.")
            mapping_arg = ColumnMapping(
                bonds=dict(raw_map.get("bonds", {})),
                curves=dict(raw_map.get("curves", {})),
                trades=dict(raw_map.get("trades", {})),
                requests=dict(raw_map.get("requests", {})),
            )
    except Exception as exc:
        st.error(f"Invalid Column Mapping JSON: {exc}")
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        in_path = tmp / "uploaded.csv"
        out_path = tmp / "predictions.csv"
        rej_path = tmp / "rejects.json"
        in_path.write_bytes(uploaded.getvalue())

        raw_cols: set[str] = set()
        if in_path.stat().st_size > 0:
            try:
                raw_cols = set(pd.read_csv(in_path, nrows=0).columns)
            except Exception:
                raw_cols = set()

        has_inline = {"issue_date", "maturity_date", "coupon_rate"}.issubset(raw_cols)
        n_priced, n_rej = run_predict_pipeline(
            input_path=in_path,
            output_path=out_path,
            model_path=UI_MODEL_PATH,
            bonds_path=None if has_inline else SAMPLE_DIR / "bonds.csv",
            curves_path=SAMPLE_DIR / "curves.csv",
            trades_path=SAMPLE_DIR / "trades.csv",
            rejects_path=rej_path,
            adaptive=adaptive,
            mapping=mapping_arg,
        )

        st.info(f"Priced **{n_priced}** rows | Rejected **{n_rej}** rows (SYNTHETIC model & curve)")
        pred_text = out_path.read_text(encoding="utf-8")
        rej_text = rej_path.read_text(encoding="utf-8")
        try:
            pred_df = pd.read_csv(out_path)
        except Exception:
            pred_df = pd.DataFrame()

        if not pred_df.empty:
            active_bonds = bonds_by_id
            active_store = base_store
            if has_inline:
                inline_bonds, _ = load_bonds(in_path, mapping=mapping_arg)
                if inline_bonds:
                    active_bonds = {**bonds_by_id, **{b.bond_id: b for b in inline_bonds}}
                    active_store = PointInTimeFeatureStore(active_bonds, curves_by_date, base_solved)

            enriched_df = enrich_batch_with_staleness(pred_df, active_bonds, active_store)
            flag_counts_df = explode_warning_flags(pred_df)
            grade_ch, flag_ch, stale_ch = build_batch_analytics_charts(enriched_df, flag_counts_df)

            b1, b2 = st.columns(2)
            with b1:
                st.altair_chart(grade_ch, width="stretch")
            with b2:
                st.altair_chart(flag_ch, width="stretch")
            st.altair_chart(stale_ch, width="stretch")

            st.markdown("**Filterable Priced Instruments**")
            f1, f2, f3 = st.columns(3)
            with f1:
                sel_grades = st.multiselect("Grades", options=["A", "B", "C", "D"], default=["A", "B", "C", "D"])
            with f2:
                flag_opts = ["ALL"] + list(flag_counts_df["Warning Flag"])
                sel_flag = st.selectbox("Warning Flag", options=flag_opts, index=0)
            with f3:
                bond_search = st.text_input("Search Bond ID", value="", key="batch_bond_search").strip().upper()

            filtered = enriched_df[enriched_df["confidence_grade"].isin(sel_grades)]
            if sel_flag != "ALL":
                if sel_flag == "NONE":
                    filtered = filtered[filtered["warning_flags"].fillna("").str.strip() == ""]
                else:
                    filtered = filtered[filtered["warning_flags"].fillna("").str.contains(sel_flag, regex=False)]
            if bond_search:
                filtered = filtered[filtered["bond_id"].astype(str).str.upper().str.contains(bond_search, regex=False)]

            st.dataframe(filtered, width="stretch", hide_index=True)
            st.download_button(
                "Download Filtered Predictions CSV",
                data=filtered.to_csv(index=False),
                file_name="filtered_predictions.csv",
                mime="text/csv",
            )
        else:
            st.write("No priced instruments in this upload.")

        rej_list = json.loads(rej_text)
        st.markdown("**Rejected Rows**")
        if rej_list:
            st.dataframe(pd.DataFrame(rej_list), width="stretch", hide_index=True)
        else:
            st.write("No rejected rows.")

        d1, d2 = st.columns(2)
        d1.download_button("Download predictions.csv", data=pred_text, file_name="predictions.csv", mime="text/csv")
        d2.download_button("Download rejects.json", data=rej_text, file_name="rejects.json", mime="application/json")


def _render_benchmarks_tab() -> None:
    st.subheader("Phase 7 Evaluation & Benchmarks (Synthetic Data)")
    if not BENCHMARK_JSON_PATH.exists():
        st.info(
            f"Benchmark file `{BENCHMARK_JSON_PATH}` was not found in this environment. "
            "Run `make benchmark` (or `python scripts/run_benchmarks.py`) to generate `outputs/phase7_benchmarks.json` "
            "and `outputs/calibration_plot.svg`."
        )
        return

    try:
        bench = json.loads(BENCHMARK_JSON_PATH.read_text(encoding="utf-8"))
        ev = bench["evaluation"]
    except Exception as exc:
        st.error(f"Could not parse `{BENCHMARK_JSON_PATH}`: {exc}")
        return

    level_label = st.selectbox("Target Confidence Level", options=["95%", "90%", "80%"], index=0)
    level_num = int(level_label.rstrip("%"))
    cov_key = f"cov_{level_num}"
    width_key = f"width_{level_num}_bps"
    target_cov = level_num / 100.0

    models = ev.get("models", {})
    if models:
        st.markdown("**Baseline vs. Monotonic LightGBM (Synthetic `seed=42` Test Trades)**")
        m_rows = []
        for m_name, m_stats in models.items():
            ov = m_stats.get("overall", {})
            st_stats = m_stats.get("stress", {})
            il_stats = m_stats.get("illiquid", {})
            m_rows.append(
                {
                    "Model": m_name,
                    "Fit (s)": m_stats.get("fit_seconds"),
                    "Overall MAE (bps)": round(float(ov.get("mae_bps", float("nan"))), 2),
                    "Overall RMSE (bps)": round(float(ov.get("rmse_bps", float("nan"))), 2),
                    "Illiquid MAE (bps)": round(float(il_stats.get("mae_bps", float("nan"))), 2),
                    "Stress MAE (bps)": round(float(st_stats.get("mae_bps", float("nan"))), 2),
                }
            )
        st.dataframe(pd.DataFrame(m_rows), width="stretch", hide_index=True)

    reg_df = benchmark_coverage_df(
        ev.get("conformal_static", {}),
        ev.get("conformal_adaptive", {}),
        cov_key,
        width_key,
        ["overall", "normal", "stress", "illiquid", "cold_start"],
    )
    rtg_df = benchmark_coverage_df(
        ev.get("by_rating_static", {}),
        ev.get("by_rating_adaptive", {}),
        cov_key,
        width_key,
        list(RATING_ORDER),
    )
    liq_df = benchmark_coverage_df(
        ev.get("by_liquidity_static", {}),
        ev.get("by_liquidity_adaptive", {}),
        cov_key,
        width_key,
        ["liquid", "moderate", "illiquid_or_cold"],
    )

    c1, c2 = st.columns(2)
    with c1:
        st.altair_chart(
            build_benchmark_coverage_chart(reg_df, f"Coverage by Regime ({level_label} Target)", target_cov, ["overall", "normal", "stress", "illiquid", "cold_start"]),
            width="stretch",
        )
    with c2:
        st.altair_chart(
            build_benchmark_coverage_chart(rtg_df, f"Coverage by Rating ({level_label} Target)", target_cov, list(RATING_ORDER)),
            width="stretch",
        )

    c3, c4 = st.columns(2)
    with c3:
        st.altair_chart(
            build_benchmark_coverage_chart(liq_df, f"Coverage by Liquidity ({level_label} Target)", target_cov, ["liquid", "moderate", "illiquid_or_cold"]),
            width="stretch",
        )
    with c4:
        rt_info = bench.get("benchmarks", {})
        lat = rt_info.get("single_request_latency_ms", {})
        thr = rt_info.get("batch_throughput", {})
        if lat or thr:
            st.markdown("**Runtime Latency & Batch Throughput**")
            rt_rows = [
                {"Metric": "Single-bond p50 / p95 / p99", "Measured": f"{lat.get('p50')} / {lat.get('p95')} / {lat.get('p99')} ms"},
                {"Metric": "1x Batch (100 bonds)", "Measured": f"{thr.get('1x_100', {}).get('elapsed_seconds')}s ({thr.get('1x_100', {}).get('bonds_per_second')}/s)"},
                {"Metric": "10x Batch (1000 bonds)", "Measured": f"{thr.get('10x_1000', {}).get('elapsed_seconds')}s ({thr.get('10x_1000', {}).get('bonds_per_second')}/s)"},
            ]
            st.dataframe(pd.DataFrame(rt_rows), width="stretch", hide_index=True)

    svg_path = Path(str(bench.get("calibration_svg", "outputs/calibration_plot.svg")))
    if svg_path.exists():
        st.markdown("**Calibration Reliability Plot**")
        st.image(str(svg_path))
    else:
        st.info(f"Calibration plot `{svg_path}` not found; run `make benchmark` to regenerate it.")


def main() -> None:
    st.set_page_config(page_title="Illiquid Bond Valuation & Uncertainty", layout="wide")
    st.title("Illiquid Fixed-Income Valuation & Conformal Uncertainty")
    st.warning(
        "**SYNTHETIC DATA NOTICE**: Sample curves, trades, and reference bonds are 100% synthetic. "
        "Conformal intervals rely on exchangeability and can miss target coverage during sudden market shifts "
        "(adaptive rolling recalibration and `MARKET_SHIFT_DETECTED` flags help surface regime changes)."
    )

    bundle, bonds_by_id, curves_by_date, trades, base_solved, base_store = load_ui_context()
    sorted_curve_dates = sorted(curves_by_date.keys())
    max_curve_date = sorted_curve_dates[-1]
    min_curve_date = sorted_curve_dates[0]

    adaptive = st.sidebar.checkbox("Enable point-in-time adaptive conformal recalibration", value=True)
    st.sidebar.caption(
        f"Loaded sample universe: {len(bonds_by_id)} bonds, {len(trades)} trades, "
        f"curves {min_curve_date} to {max_curve_date}."
    )
    st.sidebar.caption(
        f"Chronological splits: scale <= {bundle.scale_end}, cal <= {bundle.cal_end} (cal_n={bundle.calibrator.n_calibration})."
    )

    regime_df, stress_start = load_regime_table(curves_by_date, base_solved, bonds_by_id, base_store, bundle)

    tab_single, tab_regime, tab_csv, tab_bench = st.tabs(
        ["Single Bond", "Market Regime", "Batch Upload", "Benchmarks"]
    )

    with tab_single:
        _render_single_bond_tab(
            bundle=bundle,
            bonds_by_id=bonds_by_id,
            curves_by_date=curves_by_date,
            sorted_curve_dates=sorted_curve_dates,
            trades=trades,
            base_solved=base_solved,
            base_store=base_store,
            adaptive=adaptive,
        )

    with tab_regime:
        _render_market_regime_tab(
            regime_df=regime_df,
            stress_start=stress_start,
            sorted_curve_dates=sorted_curve_dates,
        )

    with tab_csv:
        _render_batch_upload_tab(
            bonds_by_id=bonds_by_id,
            curves_by_date=curves_by_date,
            base_solved=base_solved,
            base_store=base_store,
            adaptive=adaptive,
        )

    with tab_bench:
        _render_benchmarks_tab()


if __name__ == "__main__":
    main()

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

from valuation.adapters import load_bonds, load_curves, load_trades
from valuation.cli import ModelBundle, run_predict_pipeline, train_and_save_bundle
from valuation.features import PointInTimeFeatureStore, get_curve_as_of, solve_historical_trade_spreads
from valuation.schemas import KNOWN_SECTORS, RATING_ORDER, SENIORITY_ORDER, BondReference, ValuationRequest
from valuation.uncertainty import AdaptiveConfig, build_valuation_outputs_point_in_time

SAMPLE_DIR = Path("data/sample")
UI_MODEL_PATH = Path("/tmp/ui_model_bundle.pkl")


@st.cache_resource(show_spinner="Training valuation model on synthetic sample data...")
def load_ui_context() -> tuple[ModelBundle, dict[str, BondReference], dict, list]:
    """Train/cache ModelBundle and sample reference data once for the UI session."""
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
    return bundle, bonds_by_id, curves_by_date, trades


def main() -> None:
    st.set_page_config(page_title="Illiquid Bond Valuation & Uncertainty", layout="wide")
    st.title("Illiquid Fixed-Income Valuation & Conformal Uncertainty")
    st.warning(
        "**SYNTHETIC DATA NOTICE**: Sample curves, trades, and reference bonds are 100% synthetic. "
        "Conformal intervals rely on exchangeability and can miss target coverage during sudden market shifts "
        "(adaptive rolling recalibration and `MARKET_SHIFT_DETECTED` flags help surface regime changes)."
    )

    bundle, bonds_by_id, curves_by_date, trades = load_ui_context()
    sorted_curve_dates = sorted(curves_by_date.keys())
    max_curve_date = sorted_curve_dates[-1]
    min_curve_date = sorted_curve_dates[0]

    adaptive = st.sidebar.checkbox("Enable point-in-time adaptive conformal recalibration", value=True)
    st.sidebar.caption(
        f"Loaded sample universe: {len(bonds_by_id)} bonds, {len(trades)} trades, "
        f"curves {min_curve_date} to {max_curve_date}."
    )

    tab_single, tab_csv = st.tabs(["Single Bond Valuation", "Batch CSV Upload"])

    with tab_single:
        st.subheader("Value a Single Fixed-Income Instrument")
        with st.form("single_bond_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                bond_id = st.text_input("Bond ID", value="UI-BOND-001")
                issue_date = st.date_input("Issue Date", value=date(2024, 1, 15))
                maturity_date = st.date_input("Maturity Date", value=date(2029, 1, 15))
                valuation_date = st.date_input(
                    "Valuation Date",
                    value=max_curve_date,
                    min_value=min_curve_date,
                    max_value=max_curve_date,
                )
            with c2:
                coupon_pct = st.number_input("Coupon (%)", min_value=0.0, max_value=30.0, value=6.0, step=0.25)
                frequency = st.selectbox("Coupon Frequency", options=[2, 1, 4, 0], index=0)
                day_count = st.selectbox(
                    "Day Count",
                    options=["30/360 US", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT ICMA"],
                    index=0,
                )
                issue_size_m = st.number_input("Issue Size ($M)", min_value=1.0, max_value=10000.0, value=250.0, step=25.0)
            with c3:
                rating = st.selectbox("Credit Rating", options=list(RATING_ORDER) + ["UNKNOWN"], index=3)
                sector = st.selectbox("Sector", options=list(KNOWN_SECTORS) + ["Aerospace (Unseen)"], index=0)
                seniority = st.selectbox("Seniority", options=list(SENIORITY_ORDER), index=1)
                is_callable = st.checkbox("Callable", value=False)
                call_date = st.date_input("Call Date (if callable)", value=date(2027, 1, 15))
                call_price = st.number_input("Call Price (if callable)", min_value=1.0, max_value=200.0, value=100.0)

            submitted = st.form_submit_button("Price Bond")

        if submitted:
            try:
                bond = BondReference(
                    bond_id=bond_id.strip(),
                    issue_date=issue_date,
                    maturity_date=maturity_date,
                    coupon_rate=coupon_pct / 100.0,
                    frequency=int(frequency),
                    day_count=day_count,
                    rating=rating,
                    sector="Aerospace" if sector.startswith("Aerospace") else sector,
                    seniority=seniority,
                    issue_size=issue_size_m * 1e6,
                    is_callable=is_callable,
                    call_date=call_date if is_callable else None,
                    call_price=call_price if is_callable else None,
                )
                req = ValuationRequest(bond_id=bond.bond_id, valuation_date=valuation_date)
                curve = get_curve_as_of(curves_by_date, sorted_curve_dates, valuation_date)
                if curve is None:
                    raise ValueError(f"No government curve on or before {valuation_date}.")
                if bond.maturity_date <= valuation_date:
                    raise ValueError(f"MATURED_BOND: maturity_date {bond.maturity_date} <= valuation_date {valuation_date}.")

                local_bonds = dict(bonds_by_id)
                local_bonds[bond.bond_id] = bond
                solved = solve_historical_trade_spreads(local_bonds, trades, curves_by_date)
                store = PointInTimeFeatureStore(local_bonds, curves_by_date, solved)
                x_req, _ = store.build_matrix_for_requests([req])
                yhat_bps = bundle.point_model.predict(x_req)
                out = build_valuation_outputs_point_in_time(
                    bonds=[bond],
                    valuation_dates=[valuation_date],
                    curves=[curve],
                    x_features=x_req,
                    yhat_spread_bps=yhat_bps,
                    point_model=bundle.point_model,
                    calibrator=bundle.calibrator,
                    store=store,
                    solved_trades=solved,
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

                intervals_df = pd.DataFrame(
                    [
                        {
                            "Confidence": f"{int(iv.level * 100)}%",
                            "Spread Lower (bps)": iv.spread_lower_bps,
                            "Spread Upper (bps)": iv.spread_upper_bps,
                            "Dirty Price Lower": iv.price_lower,
                            "Dirty Price Upper": iv.price_upper,
                        }
                        for iv in (out.interval_80, out.interval_90, out.interval_95)
                    ]
                )
                st.dataframe(intervals_df, use_container_width=True, hide_index=True)
                st.write("**Warning Flags:**", out.warning_flags if out.warning_flags else ["NONE"])
                st.download_button(
                    "Download Single Bond JSON",
                    data=json.dumps(out.model_dump(mode="json"), indent=2),
                    file_name=f"{out.bond_id}_valuation.json",
                    mime="application/json",
                )
            except Exception as exc:
                st.error(f"Bond rejected: {exc}")

    with tab_csv:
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

        if uploaded is not None:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                in_path = tmp / "uploaded.csv"
                out_path = tmp / "predictions.csv"
                rej_path = tmp / "rejects.json"
                in_path.write_bytes(uploaded.getvalue())

                mapping_arg = None
                if mapping_json.strip():
                    from valuation.adapters import ColumnMapping

                    raw_map = json.loads(mapping_json)
                    mapping_arg = ColumnMapping(
                        bonds=dict(raw_map.get("bonds", {})),
                        curves=dict(raw_map.get("curves", {})),
                        trades=dict(raw_map.get("trades", {})),
                        requests=dict(raw_map.get("requests", {})),
                    )

                raw_cols = set(pd.read_csv(in_path, nrows=0).columns) if in_path.stat().st_size > 0 else set()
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

                pred_df = pd.read_csv(out_path)
                st.markdown("**Priced Instruments**")
                st.dataframe(pred_df, use_container_width=True, hide_index=True)

                rej_list = json.loads(rej_text)
                st.markdown("**Rejected Rows**")
                if rej_list:
                    st.dataframe(pd.DataFrame(rej_list), use_container_width=True, hide_index=True)
                else:
                    st.write("No rejected rows.")

                d1, d2 = st.columns(2)
                d1.download_button("Download predictions.csv", data=pred_text, file_name="predictions.csv", mime="text/csv")
                d2.download_button("Download rejects.json", data=rej_text, file_name="rejects.json", mime="application/json")


if __name__ == "__main__":
    main()

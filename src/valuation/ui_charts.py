"""Altair chart builders and point-in-time data extractors for the Streamlit UI.

All calculations delegate directly to the existing pricing, feature store,
point model, and conformal uncertainty modules without duplicating logic.
"""

from __future__ import annotations

from bisect import bisect_left
from datetime import date

import altair as alt
import numpy as np
import pandas as pd

from valuation.curve import NelsonSiegelCurve
from valuation.features import FEATURE_COLUMNS, PointInTimeFeatureStore, SolvedTrade, bond_ref_to_terms
from valuation.model import SpreadModel
from valuation.pricing import PricingDomainError, price_bond
from valuation.schemas import RATING_ORDER, BondReference, ValuationOutput, ValuationRequest
from valuation.uncertainty import AdaptiveConfig, build_valuation_outputs_point_in_time


def _intervals_long_df(outputs_by_mode: dict[str, ValuationOutput], metric: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for mode, out in outputs_by_mode.items():
        pt = out.predicted_spread_bps if metric == "spread" else out.point_dirty_price
        for label, iv in (("95%", out.interval_95), ("90%", out.interval_90), ("80%", out.interval_80)):
            lo = iv.spread_lower_bps if metric == "spread" else iv.price_lower
            hi = iv.spread_upper_bps if metric == "spread" else iv.price_upper
            rows.append(
                {
                    "Mode": mode,
                    "Level": label,
                    "RowLabel": f"{mode} ({label})" if len(outputs_by_mode) > 1 else label,
                    "Lower": float(lo),
                    "Upper": float(hi),
                    "Point": float(pt),
                    "Width": float(hi - lo),
                }
            )
    return pd.DataFrame(rows)


def build_interval_chart(
    outputs_by_mode: dict[str, ValuationOutput],
    metric: str = "spread",
) -> alt.Chart:
    """Build horizontal 80/90/95% interval + point-estimate Altair chart."""
    df = _intervals_long_df(outputs_by_mode, metric=metric)
    x_title = "Credit Spread (bps)" if metric == "spread" else "Dirty Price (% of par)"
    title = "Spread Prediction Intervals" if metric == "spread" else "Dirty Price Prediction Intervals"

    level_colors = alt.Scale(domain=["95%", "90%", "80%"], range=["#93c5fd", "#3b82f6", "#1d4ed8"])
    y_order = list(df["RowLabel"].unique())

    bars = (
        alt.Chart(df)
        .mark_bar(height=16, cornerRadius=3)
        .encode(
            y=alt.Y("RowLabel:N", sort=y_order, title="Mode / Confidence"),
            x=alt.X("Lower:Q", title=x_title, scale=alt.Scale(zero=False)),
            x2="Upper:Q",
            color=alt.Color("Level:N", scale=level_colors, title="Level"),
            tooltip=[
                "Mode:N",
                "Level:N",
                alt.Tooltip("Lower:Q", format=".2f"),
                alt.Tooltip("Point:Q", format=".2f"),
                alt.Tooltip("Upper:Q", format=".2f"),
                alt.Tooltip("Width:Q", format=".2f"),
            ],
        )
    )
    points = (
        alt.Chart(df)
        .mark_point(shape="diamond", size=90, filled=True, color="#dc2626")
        .encode(
            y=alt.Y("RowLabel:N", sort=y_order),
            x=alt.X("Point:Q"),
            tooltip=["Mode:N", alt.Tooltip("Point:Q", format=".4f", title="Point Estimate")],
        )
    )
    return (bars + points).properties(title=title, height=max(140, 34 * len(y_order)))


def compute_bond_spread_history(
    store: PointInTimeFeatureStore,
    bond_id: str,
    valuation_date: date,
) -> pd.DataFrame:
    """Return strictly pre-valuation solved spreads (trade_date < valuation_date) for `bond_id`."""
    dates = store._by_bond_dates.get(bond_id, [])
    spreads = store._by_bond_spreads.get(bond_id)
    if not dates or spreads is None:
        return pd.DataFrame(columns=["trade_date", "spread_bps"])
    end_idx = bisect_left(dates, valuation_date)
    if end_idx == 0:
        return pd.DataFrame(columns=["trade_date", "spread_bps"])
    return pd.DataFrame(
        {
            "trade_date": pd.to_datetime(dates[:end_idx]),
            "spread_bps": np.asarray(spreads[:end_idx], dtype=float),
        }
    )


def build_spread_history_chart(
    history_df: pd.DataFrame,
    valuation_date: date,
    predicted_spread_bps: float,
    bond_id: str,
) -> alt.Chart:
    """Plot historical solved spreads strictly before valuation_date with estimate marked."""
    val_ts = pd.Timestamp(valuation_date)
    ref_df = pd.DataFrame(
        {
            "trade_date": [val_ts],
            "predicted_spread_bps": [float(predicted_spread_bps)],
            "label": [f"Val Date ({valuation_date.isoformat()})"],
        }
    )

    pts = (
        alt.Chart(history_df)
        .mark_line(point=alt.OverlayMarkDef(size=65, filled=True), color="#2563eb")
        .encode(
            x=alt.X("trade_date:T", title="Trade Date (strictly < Valuation Date)"),
            y=alt.Y("spread_bps:Q", title="Solved Spread (bps)", scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("trade_date:T", title="Trade Date"),
                alt.Tooltip("spread_bps:Q", format=".2f", title="Solved Spread (bps)"),
            ],
        )
    )
    val_rule = (
        alt.Chart(ref_df)
        .mark_rule(strokeDash=[5, 4], color="#dc2626", strokeWidth=2)
        .encode(
            x="trade_date:T",
            tooltip=["label:N"],
        )
    )
    est_pt = (
        alt.Chart(ref_df)
        .mark_point(shape="diamond", size=140, filled=True, color="#dc2626")
        .encode(
            x="trade_date:T",
            y="predicted_spread_bps:Q",
            tooltip=[
                alt.Tooltip("label:N", title="Valuation"),
                alt.Tooltip("predicted_spread_bps:Q", format=".2f", title="Predicted Spread (bps)"),
            ],
        )
    )
    return (pts + val_rule + est_pt).properties(
        title=f"Historical Solved Spreads for {bond_id} (< {valuation_date.isoformat()})",
        height=260,
    )


def compute_rating_whatif(
    bond: BondReference,
    valuation_date: date,
    store: PointInTimeFeatureStore,
    point_model: SpreadModel,
) -> pd.DataFrame:
    """Predict spread across AAA..B using real PointInTimeFeatureStore features for each rating."""
    alt_bonds = [bond.model_copy(update={"rating": rtg}) for rtg in RATING_ORDER]
    rows = [store.build_row(b, valuation_date) for b in alt_bonds]
    x_df = pd.DataFrame(rows, columns=list(FEATURE_COLUMNS))
    preds = point_model.predict(x_df)
    return pd.DataFrame(
        {
            "Rating": list(RATING_ORDER),
            "Predicted Spread (bps)": [round(float(p), 2) for p in preds],
            "Comp Rating Spread (bps)": [round(float(r["comp_rating_spread_bps"]), 2) for r in rows],
            "Selected": [rtg == bond.rating for rtg in RATING_ORDER],
        }
    )


def build_rating_whatif_chart(whatif_df: pd.DataFrame) -> alt.Chart:
    """Bar chart showing monotonic AAA..B spread progression for the same bond."""
    return (
        alt.Chart(whatif_df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Rating:N", sort=list(RATING_ORDER), title="Hypothetical Rating"),
            y=alt.Y("Predicted Spread (bps):Q", title="Predicted Spread (bps)"),
            color=alt.condition(
                alt.datum.Selected,
                alt.value("#dc2626"),
                alt.value("#3b82f6"),
            ),
            tooltip=[
                "Rating:N",
                alt.Tooltip("Predicted Spread (bps):Q", format=".2f"),
                alt.Tooltip("Comp Rating Spread (bps):Q", format=".2f"),
                "Selected:N",
            ],
        )
        .properties(title="Rating What-If Curve (AAA → B)", height=260)
    )


def compute_price_vs_spread_curve(
    bond: BondReference,
    valuation_date: date,
    curve: NelsonSiegelCurve,
    out: ValuationOutput,
    n_points: int = 35,
) -> pd.DataFrame:
    """Sweep spreads around the 95% interval and compute real clean/dirty prices via price_bond."""
    terms = bond_ref_to_terms(bond)
    comp_freq = 2 if bond.frequency == 0 else bond.frequency
    lo_bps = max(
        -comp_freq * 10_000.0 + 50.0,
        min(out.interval_95.spread_lower_bps - 50.0, out.predicted_spread_bps - 75.0),
    )
    hi_bps = max(lo_bps + 40.0, out.interval_95.spread_upper_bps + 50.0, out.predicted_spread_bps + 75.0)
    grid = sorted(set(list(np.linspace(lo_bps, hi_bps, n_points)) + [float(out.predicted_spread_bps)]))

    rows: list[dict[str, float]] = []
    for s_bps in grid:
        try:
            priced = price_bond(terms, valuation_date, curve, spread=float(s_bps) / 10_000.0)
        except PricingDomainError:
            continue
        rows.append(
            {
                "Spread (bps)": float(s_bps),
                "Dirty Price": float(priced.dirty_price),
                "Clean Price": float(priced.clean_price),
            }
        )
    return pd.DataFrame(rows)


def build_price_spread_chart(curve_df: pd.DataFrame, out: ValuationOutput) -> alt.Chart:
    """Plot clean/dirty price vs spread curve with point estimate and 95% interval band."""
    long_df = curve_df.melt(
        id_vars=["Spread (bps)"],
        value_vars=["Dirty Price", "Clean Price"],
        var_name="Price Type",
        value_name="Price",
    )
    band_df = pd.DataFrame(
        [{"lo": float(out.interval_95.spread_lower_bps), "hi": float(out.interval_95.spread_upper_bps)}]
    )
    pt_df = pd.DataFrame(
        [
            {"Spread (bps)": float(out.predicted_spread_bps), "Price": float(out.point_dirty_price), "Price Type": "Dirty Price"},
            {"Spread (bps)": float(out.predicted_spread_bps), "Price": float(out.point_clean_price), "Price Type": "Clean Price"},
        ]
    )

    band = (
        alt.Chart(band_df)
        .mark_rect(opacity=0.12, color="#3b82f6")
        .encode(x="lo:Q", x2="hi:Q")
    )
    lines = (
        alt.Chart(long_df)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("Spread (bps):Q", title="Credit Spread (bps)", scale=alt.Scale(zero=False)),
            y=alt.Y("Price:Q", title="Price (% of par)", scale=alt.Scale(zero=False)),
            color=alt.Color("Price Type:N", scale=alt.Scale(domain=["Dirty Price", "Clean Price"], range=["#1d4ed8", "#10b981"])),
            tooltip=[
                "Price Type:N",
                alt.Tooltip("Spread (bps):Q", format=".2f"),
                alt.Tooltip("Price:Q", format=".4f"),
            ],
        )
    )
    markers = (
        alt.Chart(pt_df)
        .mark_point(shape="diamond", size=120, filled=True, color="#dc2626")
        .encode(
            x="Spread (bps):Q",
            y="Price:Q",
            tooltip=[
                "Price Type:N",
                alt.Tooltip("Spread (bps):Q", format=".2f", title="Point Spread"),
                alt.Tooltip("Price:Q", format=".4f", title="Point Price"),
            ],
        )
    )
    return (band + lines + markers).properties(
        title="Price vs. Credit Spread Sensitivity (shaded = 95% spread interval)",
        height=260,
    )


def compute_market_regime_series(
    curves_by_date: dict[date, NelsonSiegelCurve],
    solved_trades: list[SolvedTrade],
    bonds_by_id: dict[str, BondReference],
    store: PointInTimeFeatureStore,
    point_model: SpreadModel,
    calibrator,
    scale_end: date,
    stress_days: int = 60,
) -> tuple[pd.DataFrame, date | None]:
    """Compute daily median solved market spread and point-in-time MARKET_SHIFT_DETECTED dates."""
    sorted_dates = sorted(curves_by_date.keys())
    if not sorted_dates:
        return pd.DataFrame(), None

    stress_start = sorted_dates[max(1, len(sorted_dates) - stress_days)] if len(sorted_dates) > stress_days else None

    by_date_spreads: dict[date, list[float]] = {}
    for tr in solved_trades:
        by_date_spreads.setdefault(tr.trade_date, []).append(tr.spread_bps)

    # Probe real MARKET_SHIFT_DETECTED across all curve dates after scale_end using one active bond per date.
    shift_by_date: dict[date, bool] = {}
    probe_bonds: list[BondReference] = []
    probe_dates: list[date] = []
    probe_curves: list[NelsonSiegelCurve] = []
    probe_reqs: list[ValuationRequest] = []
    all_bonds = sorted(bonds_by_id.values(), key=lambda b: b.maturity_date, reverse=True)

    for d in sorted_dates:
        if d <= scale_end:
            continue
        active = next((b for b in all_bonds if b.issue_date <= d < b.maturity_date), None)
        if active is not None:
            probe_bonds.append(active)
            probe_dates.append(d)
            probe_curves.append(curves_by_date[d])
            probe_reqs.append(ValuationRequest(bond_id=active.bond_id, valuation_date=d))

    if probe_reqs:
        x_probe, _ = store.build_matrix_for_requests(probe_reqs)
        yhat_probe = point_model.predict(x_probe)
        outs = build_valuation_outputs_point_in_time(
            bonds=probe_bonds,
            valuation_dates=probe_dates,
            curves=probe_curves,
            x_features=x_probe,
            yhat_spread_bps=yhat_probe,
            point_model=point_model,
            calibrator=calibrator,
            store=store,
            solved_trades=solved_trades,
            adaptive=True,
            config=AdaptiveConfig(),
            is_synthetic=True,
        )
        for d, o in zip(probe_dates, outs):
            shift_by_date[d] = "MARKET_SHIFT_DETECTED" in o.warning_flags

    rows: list[dict[str, object]] = []
    for d in sorted_dates:
        vals = by_date_spreads.get(d, [])
        rows.append(
            {
                "date": pd.Timestamp(d),
                "date_obj": d,
                "daily_median_spread_bps": float(np.median(vals)) if vals else np.nan,
                "trade_count": len(vals),
                "in_stress_window": bool(stress_start is not None and d >= stress_start),
                "market_shift_detected": bool(shift_by_date.get(d, False)),
            }
        )
    df = pd.DataFrame(rows)
    df["rolling_median_spread_bps"] = (
        df["daily_median_spread_bps"].interpolate(limit_area="inside").rolling(window=10, min_periods=1).median()
    )
    return df, stress_start


def build_market_regime_chart(
    regime_df: pd.DataFrame,
    slider_date: date,
    stress_start: date | None,
) -> alt.Chart:
    """Plot median solved spread over time up to slider_date with stress shading & shift flags."""
    visible = regime_df[regime_df["date_obj"] <= slider_date].copy()
    layers: list[alt.Chart] = []

    if stress_start is not None and slider_date >= stress_start:
        band_df = pd.DataFrame([{"start": pd.Timestamp(stress_start), "end": pd.Timestamp(slider_date)}])
        layers.append(
            alt.Chart(band_df)
            .mark_rect(opacity=0.14, color="#ef4444")
            .encode(x="start:T", x2="end:T")
        )

    trade_pts = visible.dropna(subset=["daily_median_spread_bps"])
    if not trade_pts.empty:
        layers.append(
            alt.Chart(trade_pts)
            .mark_point(size=32, opacity=0.45, color="#64748b")
            .encode(
                x=alt.X("date:T", title="Date"),
                y=alt.Y("daily_median_spread_bps:Q", title="Solved Market Spread (bps)", scale=alt.Scale(zero=False)),
                tooltip=[
                    alt.Tooltip("date:T", title="Date"),
                    alt.Tooltip("daily_median_spread_bps:Q", format=".1f", title="Daily Median (bps)"),
                    alt.Tooltip("trade_count:Q", title="Trades"),
                ],
            )
        )

    roll_pts = visible.dropna(subset=["rolling_median_spread_bps"])
    if not roll_pts.empty:
        layers.append(
            alt.Chart(roll_pts)
            .mark_line(color="#1d4ed8", strokeWidth=2.5)
            .encode(
                x="date:T",
                y="rolling_median_spread_bps:Q",
                tooltip=[
                    alt.Tooltip("date:T", title="Date"),
                    alt.Tooltip("rolling_median_spread_bps:Q", format=".1f", title="10d Rolling Median (bps)"),
                    alt.Tooltip("market_shift_detected:N", title="MARKET_SHIFT_DETECTED"),
                ],
            )
        )

    shift_pts = visible[visible["market_shift_detected"] & visible["rolling_median_spread_bps"].notna()]
    if not shift_pts.empty:
        layers.append(
            alt.Chart(shift_pts)
            .mark_point(shape="triangle-up", size=75, filled=True, color="#dc2626")
            .encode(
                x="date:T",
                y="rolling_median_spread_bps:Q",
                tooltip=[
                    alt.Tooltip("date:T", title="Shift Flagged Date"),
                    alt.Tooltip("rolling_median_spread_bps:Q", format=".1f", title="Rolling Median (bps)"),
                ],
            )
        )

    val_df = pd.DataFrame([{"date": pd.Timestamp(slider_date)}])
    layers.append(alt.Chart(val_df).mark_rule(color="#0f172a", strokeDash=[4, 4]).encode(x="date:T"))

    return alt.layer(*layers).properties(
        title="Median Solved Market Spread Over Time (shaded = stress period, ▲ = MARKET_SHIFT_DETECTED)",
        height=320,
    )


def enrich_batch_with_staleness(
    pred_df: pd.DataFrame,
    bonds_by_id: dict[str, BondReference],
    store: PointInTimeFeatureStore,
) -> pd.DataFrame:
    """Augment prediction rows with 95% interval width and real PIT days_since_last_trade."""
    out_df = pred_df.copy()
    if out_df.empty:
        out_df["price_95_width"] = pd.Series(dtype=float)
        out_df["spread_95_width_bps"] = pd.Series(dtype=float)
        out_df["days_since_last_trade"] = pd.Series(dtype=float)
        out_df["is_cold_start"] = pd.Series(dtype=bool)
        return out_df

    out_df["price_95_width"] = out_df["price_95_upper"].astype(float) - out_df["price_95_lower"].astype(float)
    out_df["spread_95_width_bps"] = (
        out_df["spread_95_upper_bps"].astype(float) - out_df["spread_95_lower_bps"].astype(float)
    )

    days_list: list[float] = []
    cold_list: list[bool] = []
    for row in out_df.itertuples(index=False):
        bid = str(row.bond_id)
        v_date = date.fromisoformat(str(row.valuation_date))
        bond = bonds_by_id.get(bid)
        if bond is None:
            days_list.append(float("nan"))
            cold_list.append(True)
            continue
        try:
            feat = store.build_row(bond, v_date)
            days_list.append(float(feat["days_since_last_trade"]))
            cold_list.append(float(feat["is_cold_start"]) > 0.5)
        except Exception:
            days_list.append(float("nan"))
            cold_list.append(True)

    out_df["days_since_last_trade"] = days_list
    out_df["is_cold_start"] = cold_list
    return out_df


def explode_warning_flags(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Count occurrences of each warning flag in a prediction DataFrame."""
    counts: dict[str, int] = {}
    if "warning_flags" not in pred_df.columns or pred_df.empty:
        return pd.DataFrame(columns=["Warning Flag", "Count"])
    for raw in pred_df["warning_flags"].fillna(""):
        parts = [p.strip() for p in str(raw).split("|") if p.strip()]
        if not parts:
            counts["NONE"] = counts.get("NONE", 0) + 1
        else:
            for flag in parts:
                counts[flag] = counts.get(flag, 0) + 1
    rows = [{"Warning Flag": k, "Count": v} for k, v in counts.items()]
    return pd.DataFrame(rows).sort_values("Count", ascending=False, ignore_index=True)


def build_batch_analytics_charts(
    enriched_df: pd.DataFrame,
    flag_counts_df: pd.DataFrame,
) -> tuple[alt.Chart, alt.Chart, alt.Chart]:
    """Create Grade Distribution, Warning Flag Counts, and Price Width vs Staleness charts."""
    grade_order = ["A", "B", "C", "D"]
    grade_df = (
        enriched_df["confidence_grade"]
        .value_counts()
        .reindex(grade_order, fill_value=0)
        .rename_axis("Grade")
        .reset_index(name="Count")
    )
    grade_chart = (
        alt.Chart(grade_df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Grade:N", sort=grade_order),
            y=alt.Y("Count:Q"),
            color=alt.Color(
                "Grade:N",
                scale=alt.Scale(domain=grade_order, range=["#16a34a", "#2563eb", "#f59e0b", "#dc2626"]),
                legend=None,
            ),
            tooltip=["Grade:N", "Count:Q"],
        )
        .properties(title="Confidence Grade Distribution", height=230)
    )

    flag_chart = (
        alt.Chart(flag_counts_df)
        .mark_bar(color="#6366f1", cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
        .encode(
            y=alt.Y("Warning Flag:N", sort="-x"),
            x=alt.X("Count:Q"),
            tooltip=["Warning Flag:N", "Count:Q"],
        )
        .properties(title="Warning Flag Counts", height=230)
    )

    scatter_df = enriched_df.dropna(subset=["days_since_last_trade"]).copy()
    staleness_chart = (
        alt.Chart(scatter_df)
        .mark_circle(size=75, opacity=0.8)
        .encode(
            x=alt.X("days_since_last_trade:Q", title="Days Since Last Trade (Staleness)"),
            y=alt.Y("price_95_width:Q", title="95% Dirty Price Interval Width"),
            color=alt.Color(
                "confidence_grade:N",
                scale=alt.Scale(domain=grade_order, range=["#16a34a", "#2563eb", "#f59e0b", "#dc2626"]),
                title="Grade",
            ),
            tooltip=[
                "bond_id:N",
                "valuation_date:N",
                alt.Tooltip("days_since_last_trade:Q", format=".0f"),
                alt.Tooltip("price_95_width:Q", format=".4f"),
                "confidence_grade:N",
                "is_cold_start:N",
            ],
        )
        .properties(title="95% Price Interval Width vs. Staleness", height=260)
    )
    return grade_chart, flag_chart, staleness_chart


def benchmark_coverage_df(
    static_map: dict[str, dict[str, float]],
    adaptive_map: dict[str, dict[str, float]],
    cov_key: str,
    width_key: str,
    keys: list[str],
) -> pd.DataFrame:
    """Build tidy comparison table for Static vs Adaptive coverage on benchmark subgroups."""
    rows: list[dict[str, object]] = []
    for k in keys:
        for mode, src in (("Static", static_map), ("Adaptive", adaptive_map)):
            item = src.get(k)
            if not item:
                continue
            rows.append(
                {
                    "Subgroup": k,
                    "Mode": mode,
                    "Coverage": float(item.get(cov_key, np.nan)),
                    "Width (bps)": float(item.get(width_key, np.nan)),
                    "n": int(item.get("n", 0)),
                }
            )
    return pd.DataFrame(rows)


def build_benchmark_coverage_chart(
    df: pd.DataFrame,
    title: str,
    target_cov: float,
    x_order: list[str],
) -> alt.Chart:
    """Grouped bar chart comparing Static vs Adaptive coverage against target dashed rule."""
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
        .encode(
            x=alt.X("Subgroup:N", sort=x_order, title="Subgroup"),
            xOffset="Mode:N",
            y=alt.Y("Coverage:Q", scale=alt.Scale(domain=[0.0, 1.05]), axis=alt.Axis(format=".0%")),
            color=alt.Color("Mode:N", scale=alt.Scale(domain=["Static", "Adaptive"], range=["#94a3b8", "#2563eb"])),
            tooltip=[
                "Subgroup:N",
                "Mode:N",
                alt.Tooltip("Coverage:Q", format=".1%"),
                alt.Tooltip("Width (bps):Q", format=".1f"),
                "n:Q",
            ],
        )
    )
    target_rule = (
        alt.Chart(pd.DataFrame([{"target": target_cov}]))
        .mark_rule(color="#dc2626", strokeDash=[5, 4], strokeWidth=2)
        .encode(y="target:Q")
    )
    return (bars + target_rule).properties(title=title, height=240)

"""Point-in-time feature engineering with strict anti-leakage guarantees.

Every feature for (bond, valuation_date) is computed using ONLY:
1. Static bond reference fields (known at issuance),
2. Government zero curve available on or before valuation_date, and
3. Historical secondary-market trades with trade_date STRICTLY BEFORE valuation_date
   (trade_date < valuation_date).

Historical trade spreads are solved from observed trade prices and the curve
available on that historical trade's date—never from hidden ground-truth labels.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from datetime import date
from typing import Iterable

import numpy as np
import pandas as pd

from valuation.curve import NelsonSiegelCurve
from valuation.daycount import year_fraction
from valuation.pricing import BondTerms, PricingDomainError, SpreadSolveError, solve_spread_from_price
from valuation.schemas import (
    KNOWN_SECTORS,
    RATING_ORDER,
    RATING_TO_ORDINAL,
    SENIORITY_ORDER,
    BondReference,
    TradeObservation,
    ValuationRequest,
)

_SENIORITY_TO_ORD: dict[str, int] = {s: i for i, s in enumerate(SENIORITY_ORDER)}

NUMERIC_FEATURE_COLUMNS: tuple[str, ...] = (
    "rating_ordinal",
    "rating_is_unknown",
    "tenor_years",
    "coupon_rate",
    "frequency",
    "is_callable",
    "seniority_ordinal",
    "log_issue_size",
    "trade_count_30d",
    "trade_count_90d",
    "trade_count_all",
    "days_since_last_trade",
    "is_cold_start",
    "last_observed_spread_bps",
    "rolling_mean_spread_90d_bps",
    "comp_rating_spread_bps",
    "comp_rating_sector_spread_bps",
    "comp_market_spread_bps",
    "curve_level_2y",
    "curve_level_10y",
    "curve_slope_10y_2y",
    "curve_curvature",
    "sector_is_unseen",
)

SECTOR_FEATURE_COLUMNS: tuple[str, ...] = tuple(f"sector_{s}" for s in KNOWN_SECTORS) + ("sector_OTHER",)
FEATURE_COLUMNS: tuple[str, ...] = NUMERIC_FEATURE_COLUMNS + SECTOR_FEATURE_COLUMNS


@dataclass(frozen=True)
class SolvedTrade:
    """Historical trade with spread derived strictly from its own price and curve."""

    trade_id: str
    bond_id: str
    trade_date: date
    rating: str
    sector: str
    spread_bps: float
    trade_size: float


def bond_ref_to_terms(bond: BondReference) -> BondTerms:
    """Convert a validated BondReference into pricing BondTerms."""
    return BondTerms(
        bond_id=bond.bond_id,
        issue_date=bond.issue_date,
        maturity_date=bond.maturity_date,
        coupon_rate=bond.coupon_rate,
        frequency=bond.frequency,
        day_count=bond.day_count,
        face_value=bond.face_value,
        eom=bond.eom,
        business_day_convention=bond.business_day_convention,
        is_callable=bond.is_callable,
        call_date=bond.call_date,
        call_price=bond.call_price,
    )


def get_curve_as_of(
    curves_by_date: dict[date, NelsonSiegelCurve],
    sorted_curve_dates: list[date],
    as_of: date,
) -> NelsonSiegelCurve | None:
    """Return the curve on `as_of`, or the latest available curve strictly <= `as_of`."""
    if as_of in curves_by_date:
        return curves_by_date[as_of]
    idx = bisect_left(sorted_curve_dates, as_of)
    if idx == 0:
        return None
    return curves_by_date[sorted_curve_dates[idx - 1]]


def solve_historical_trade_spreads(
    bonds_by_id: dict[str, BondReference],
    trades: Iterable[TradeObservation],
    curves_by_date: dict[date, NelsonSiegelCurve],
) -> list[SolvedTrade]:
    """Derive spread (bps) for each historical trade from its price and contemporaneous curve."""
    sorted_curve_dates = sorted(curves_by_date.keys())
    solved: list[SolvedTrade] = []
    terms_cache: dict[str, BondTerms] = {}

    for tr in sorted(trades, key=lambda t: (t.trade_date, t.trade_id)):
        bond = bonds_by_id.get(tr.bond_id)
        if bond is None:
            continue
        curve = get_curve_as_of(curves_by_date, sorted_curve_dates, tr.trade_date)
        if curve is None:
            continue

        # If adapter already received an explicit quoted spread without price inversion needed,
        # still prefer solving from price when available to stay consistent.
        if tr.bond_id not in terms_cache:
            terms_cache[tr.bond_id] = bond_ref_to_terms(bond)
        terms = terms_cache[tr.bond_id]

        try:
            if tr.dirty_price is not None:
                spread_dec = solve_spread_from_price(terms, tr.trade_date, curve, tr.dirty_price, price_type="dirty")
            else:
                spread_dec = solve_spread_from_price(terms, tr.trade_date, curve, tr.clean_price, price_type="clean")
        except (PricingDomainError, SpreadSolveError, ValueError):
            if tr.observed_spread is not None and np.isfinite(tr.observed_spread):
                spread_dec = float(tr.observed_spread)
            else:
                continue

        if not np.isfinite(spread_dec):
            continue

        solved.append(
            SolvedTrade(
                trade_id=tr.trade_id,
                bond_id=tr.bond_id,
                trade_date=tr.trade_date,
                rating=bond.rating,
                sector=bond.sector,
                spread_bps=float(spread_dec * 10_000.0),
                trade_size=float(tr.trade_size),
            )
        )
    return solved


class PointInTimeFeatureStore:
    """Indexed store of historical solved trades enabling O(log N) strictly past-only queries."""

    def __init__(
        self,
        bonds_by_id: dict[str, BondReference],
        curves_by_date: dict[date, NelsonSiegelCurve],
        solved_trades: list[SolvedTrade],
    ) -> None:
        self.bonds_by_id = bonds_by_id
        self.curves_by_date = curves_by_date
        self.sorted_curve_dates = sorted(curves_by_date.keys())

        ordered = sorted(solved_trades, key=lambda s: (s.trade_date, s.trade_id))
        self._all_dates: list[date] = [s.trade_date for s in ordered]
        self._all_spreads: np.ndarray = np.array([s.spread_bps for s in ordered], dtype=float)
        self._all_trades: list[SolvedTrade] = ordered

        self._by_bond_dates: dict[str, list[date]] = {}
        self._by_bond_spreads: dict[str, np.ndarray] = {}
        self._by_rating_dates: dict[str, list[date]] = {}
        self._by_rating_spreads: dict[str, np.ndarray] = {}
        self._by_rs_dates: dict[tuple[str, str], list[date]] = {}
        self._by_rs_spreads: dict[tuple[str, str], np.ndarray] = {}

        bond_tmp: dict[str, list[SolvedTrade]] = {}
        rating_tmp: dict[str, list[SolvedTrade]] = {}
        rs_tmp: dict[tuple[str, str], list[SolvedTrade]] = {}

        for s in ordered:
            bond_tmp.setdefault(s.bond_id, []).append(s)
            rating_tmp.setdefault(s.rating, []).append(s)
            rs_tmp.setdefault((s.rating, s.sector), []).append(s)

        for bid, items in bond_tmp.items():
            self._by_bond_dates[bid] = [x.trade_date for x in items]
            self._by_bond_spreads[bid] = np.array([x.spread_bps for x in items], dtype=float)

        for rtg, items in rating_tmp.items():
            self._by_rating_dates[rtg] = [x.trade_date for x in items]
            self._by_rating_spreads[rtg] = np.array([x.spread_bps for x in items], dtype=float)

        for key, items in rs_tmp.items():
            self._by_rs_dates[key] = [x.trade_date for x in items]
            self._by_rs_spreads[key] = np.array([x.spread_bps for x in items], dtype=float)

    def _window_median(
        self,
        dates: list[date],
        spreads: np.ndarray,
        end_exclusive: date,
        lookback_days: int,
    ) -> float | None:
        end_idx = bisect_left(dates, end_exclusive)
        if end_idx == 0:
            return None
        start_date = date.fromordinal(end_exclusive.toordinal() - lookback_days)
        start_idx = bisect_left(dates, start_date, 0, end_idx)
        if start_idx >= end_idx:
            return None
        return float(np.median(spreads[start_idx:end_idx]))

    def build_row(self, bond: BondReference, val_date: date) -> dict[str, float]:
        """Build point-in-time feature dictionary for `(bond, val_date)`."""
        curve = get_curve_as_of(self.curves_by_date, self.sorted_curve_dates, val_date)
        if curve is None:
            raise ValueError(f"No government curve available on or before {val_date}.")

        if bond.maturity_date <= val_date:
            raise PricingDomainError(
                f"Bond {bond.bond_id} matures on/before valuation_date ({bond.maturity_date} <= {val_date})."
            )

        tenor_years = float(year_fraction(val_date, bond.maturity_date, "ACT/365F"))
        rating_ord = float(RATING_TO_ORDINAL.get(bond.rating, len(RATING_TO_ORDINAL)))
        rating_unknown = 1.0 if bond.rating not in RATING_TO_ORDINAL else 0.0
        sen_ord = float(_SENIORITY_TO_ORD.get(bond.seniority, 1))
        log_size = float(np.log1p(bond.issue_size / 1e6))

        # Strictly past bond-specific trades (trade_date < val_date via bisect_left)
        b_dates = self._by_bond_dates.get(bond.bond_id, [])
        b_spreads = self._by_bond_spreads.get(bond.bond_id)
        end_idx = bisect_left(b_dates, val_date)

        d30 = date.fromordinal(val_date.toordinal() - 30)
        d90 = date.fromordinal(val_date.toordinal() - 90)
        idx30 = bisect_left(b_dates, d30, 0, end_idx)
        idx90 = bisect_left(b_dates, d90, 0, end_idx)

        trade_count_30d = float(end_idx - idx30)
        trade_count_90d = float(end_idx - idx90)
        trade_count_all = float(end_idx)
        is_cold_start = 1.0 if end_idx == 0 else 0.0

        # Market and comparable spreads strictly before val_date.
        # Enforce cumulative max across better-or-equal ratings (AAA -> ... -> B -> UNKNOWN)
        # so sparse noisy buckets never cause a worse rating to receive a narrower comparable spread.
        comp_mkt = self._window_median(self._all_dates, self._all_spreads, val_date, 21)
        if comp_mkt is None:
            comp_mkt = self._window_median(self._all_dates, self._all_spreads, val_date, 3650)
        if comp_mkt is None:
            comp_mkt = 150.0  # Safe uninformative fallback before any trades exist

        target_ord = RATING_TO_ORDINAL.get(bond.rating, len(RATING_ORDER))
        ratings_up_to = list(RATING_ORDER[: min(target_ord + 1, len(RATING_ORDER))])

        rtg_vals: list[float] = []
        rs_vals: list[float] = []
        for rtg in ratings_up_to:
            r_dates = self._by_rating_dates.get(rtg, [])
            r_spreads = self._by_rating_spreads.get(rtg)
            r_med = self._window_median(r_dates, r_spreads, val_date, 45) if r_spreads is not None else None
            if r_med is None and r_spreads is not None:
                r_med = self._window_median(r_dates, r_spreads, val_date, 3650)
            if r_med is not None:
                rtg_vals.append(r_med)

            rs_dates = self._by_rs_dates.get((rtg, bond.sector), [])
            rs_spreads = self._by_rs_spreads.get((rtg, bond.sector))
            rs_med = self._window_median(rs_dates, rs_spreads, val_date, 60) if rs_spreads is not None else None
            if rs_med is not None:
                rs_vals.append(rs_med)

        if bond.rating not in RATING_TO_ORDINAL:
            # Check explicit UNKNOWN-rated history too if present
            u_dates = self._by_rating_dates.get("UNKNOWN", [])
            u_spreads = self._by_rating_spreads.get("UNKNOWN")
            u_med = self._window_median(u_dates, u_spreads, val_date, 45) if u_spreads is not None else None
            if u_med is not None:
                rtg_vals.append(u_med)

        comp_rtg = max(rtg_vals) if rtg_vals else comp_mkt
        comp_rs = max(rs_vals) if rs_vals else comp_rtg
        comp_rs = max(comp_rs, comp_rtg) if not rs_vals else comp_rs

        if end_idx > 0 and b_spreads is not None:
            last_trade_date = b_dates[end_idx - 1]
            days_since = float((val_date - last_trade_date).days)
            last_spread = float(b_spreads[end_idx - 1])
            mean_90d = float(np.mean(b_spreads[idx90:end_idx])) if idx90 < end_idx else last_spread
        else:
            days_since = 365.0
            last_spread = comp_rs
            mean_90d = comp_rs

        factors = curve.summary_factors()
        row: dict[str, float] = {
            "rating_ordinal": rating_ord,
            "rating_is_unknown": rating_unknown,
            "tenor_years": tenor_years,
            "coupon_rate": float(bond.coupon_rate),
            "frequency": float(bond.frequency),
            "is_callable": 1.0 if bond.is_callable else 0.0,
            "seniority_ordinal": sen_ord,
            "log_issue_size": log_size,
            "trade_count_30d": trade_count_30d,
            "trade_count_90d": trade_count_90d,
            "trade_count_all": trade_count_all,
            "days_since_last_trade": days_since,
            "is_cold_start": is_cold_start,
            "last_observed_spread_bps": last_spread,
            "rolling_mean_spread_90d_bps": mean_90d,
            "comp_rating_spread_bps": comp_rtg,
            "comp_rating_sector_spread_bps": comp_rs,
            "comp_market_spread_bps": comp_mkt,
            "curve_level_2y": factors["curve_level_2y"],
            "curve_level_10y": factors["curve_level_10y"],
            "curve_slope_10y_2y": factors["curve_slope_10y_2y"],
            "curve_curvature": factors["curve_curvature"],
            "sector_is_unseen": 0.0 if bond.sector in KNOWN_SECTORS else 1.0,
        }
        for sec in KNOWN_SECTORS:
            row[f"sector_{sec}"] = 1.0 if bond.sector == sec else 0.0
        row["sector_OTHER"] = 1.0 if bond.sector not in KNOWN_SECTORS else 0.0
        return row

    def build_matrix_for_trades(self, trades: list[SolvedTrade]) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
        """Build `(X, y_spread_bps, meta_df)` for a list of historical SolvedTrade rows."""
        rows: list[dict[str, float]] = []
        targets: list[float] = []
        meta: list[dict[str, object]] = []

        for tr in trades:
            bond = self.bonds_by_id.get(tr.bond_id)
            if bond is None:
                continue
            try:
                feat = self.build_row(bond, tr.trade_date)
            except (PricingDomainError, ValueError):
                continue
            rows.append(feat)
            targets.append(tr.spread_bps)
            meta.append(
                {
                    "trade_id": tr.trade_id,
                    "bond_id": tr.bond_id,
                    "date": tr.trade_date,
                    "rating": tr.rating,
                    "sector": tr.sector,
                    "trade_count_all": int(feat["trade_count_all"]),
                    "is_cold_start": bool(feat["is_cold_start"] > 0.5),
                }
            )

        x_df = pd.DataFrame(rows, columns=list(FEATURE_COLUMNS)) if rows else pd.DataFrame(columns=list(FEATURE_COLUMNS))
        y_arr = np.asarray(targets, dtype=float)
        meta_df = pd.DataFrame(meta)
        return x_df, y_arr, meta_df

    def build_matrix_for_requests(self, requests: list[ValuationRequest]) -> tuple[pd.DataFrame, list[ValuationRequest]]:
        """Build feature matrix `X` for valid valuation requests."""
        rows: list[dict[str, float]] = []
        valid_reqs: list[ValuationRequest] = []
        for req in requests:
            bond = self.bonds_by_id.get(req.bond_id)
            if bond is None:
                continue
            feat = self.build_row(bond, req.valuation_date)
            rows.append(feat)
            valid_reqs.append(req)
        x_df = pd.DataFrame(rows, columns=list(FEATURE_COLUMNS)) if rows else pd.DataFrame(columns=list(FEATURE_COLUMNS))
        return x_df, valid_reqs

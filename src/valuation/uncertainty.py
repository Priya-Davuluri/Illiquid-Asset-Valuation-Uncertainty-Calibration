"""Normalized split conformal uncertainty calibration for illiquid fixed-income valuation.

Mathematical formulation:
- Scale model (fitted strictly on the `scale` split, never on `train`, `cal`, or `test`):
    sigma(x) = sigma_base(x_no_staleness) * m_staleness(days_since_last_trade, is_cold_start)
  where sigma_base > 0 and m_staleness >= 1.0 is non-decreasing in staleness.
- Normalized nonconformity scores on the `calibration` split (n samples):
    a_i = |y_i - y_hat_i| / sigma(x_i)
- Finite-sample conformal quantile at level (1 - alpha) in {0.80, 0.90, 0.95}:
    rank k = ceil((n + 1) * (1 - alpha))
  If k > n (too few calibration points), returns "insufficient calibration data" rather than a
  false narrow interval.
- Liquidity-bucket grouping is supported with automatic fallback to global quantiles when a
  bucket has too few samples for finite-sample 95% validity.

Important assumption:
Conformal coverage guarantees hold under exchangeability between calibration and test points.
Under market regime shifts (e.g., sudden credit spread widening), empirical coverage can drop;
rolling recalibration mitigates shift lag when recent post-shift trades are available.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from valuation.curve import NelsonSiegelCurve
from valuation.daycount import year_fraction
from valuation.features import FEATURE_COLUMNS, bond_ref_to_terms
from valuation.pricing import price_bond
from valuation.schemas import BondReference, IntervalBounds, ValuationOutput

TARGET_LEVELS: tuple[float, ...] = (0.80, 0.90, 0.95)
STALENESS_COLUMNS: frozenset[str] = frozenset(
    {
        "trade_count_30d",
        "trade_count_90d",
        "trade_count_all",
        "days_since_last_trade",
        "is_cold_start",
    }
)
BASE_SCALE_COLUMNS: tuple[str, ...] = tuple(c for c in FEATURE_COLUMNS if c not in STALENESS_COLUMNS)


class InsufficientCalibrationDataError(ValueError):
    """Raised when calibration sample size is too small for finite-sample conformal quantile."""


def finite_sample_conformal_quantile(scores: np.ndarray, level: float) -> float:
    """Compute exact finite-sample split conformal quantile at rank ceil((n+1)*(1-alpha))."""
    if not (0.0 < level < 1.0):
        raise ValueError(f"level must be in (0, 1), got {level}.")
    arr = np.sort(np.asarray(scores, dtype=float))
    n = len(arr)
    if n == 0:
        raise InsufficientCalibrationDataError("insufficient calibration data: 0 samples.")
    rank = int(math.ceil((n + 1) * level))
    if rank > n:
        raise InsufficientCalibrationDataError(
            f"insufficient calibration data: level={level:.2f} requires rank {rank} > n={n}."
        )
    return float(arr[rank - 1])


def liquidity_bucket_from_row(row: pd.Series | dict[str, float]) -> str:
    """Assign an observable liquidity bucket strictly from pre-valuation trade counts."""
    tc90 = float(row["trade_count_90d"])
    if tc90 >= 5.0:
        return "liquid"
    if tc90 >= 1.0:
        return "moderate"
    return "illiquid_or_cold"


@dataclass
class ConformalCalibrationArtifact:
    """Fitted scale model, staleness multiplier, and conformal quantiles."""

    base_scale_pipeline: Pipeline
    staleness_iso: IsotonicRegression
    cold_start_multiplier_addon: float
    global_quantiles: dict[float, float]
    bucket_quantiles: dict[str, dict[float, float]]
    feature_means: np.ndarray
    feature_stds: np.ndarray
    n_calibration: int
    bucket_counts: dict[str, int]
    status: str = "calibrated"

    def predict_sigma(self, x: pd.DataFrame) -> np.ndarray:
        """Compute strictly positive sigma(x) = base_scale(x_no_stale) * staleness_mult(x)."""
        x_base = x[list(BASE_SCALE_COLUMNS)]
        log_scale = self.base_scale_pipeline.predict(x_base)
        base_scale = np.clip(np.exp(log_scale), 5.0, 350.0)

        days = np.maximum(0.0, x["days_since_last_trade"].to_numpy(dtype=float))
        cold = (x["is_cold_start"].to_numpy(dtype=float) > 0.5).astype(float)
        mult_days = np.maximum(1.0, self.staleness_iso.predict(days))
        mult = mult_days + self.cold_start_multiplier_addon * cold
        return np.asarray(base_scale * mult, dtype=float)

    def max_feature_zscore(self, x: pd.DataFrame) -> np.ndarray:
        """Compute max absolute standardized feature distance vs training distribution."""
        vals = x[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
        z = np.abs((vals - self.feature_means) / self.feature_stds)
        return np.nanmax(z, axis=1)


def fit_conformal_calibrator(
    x_train: pd.DataFrame,
    x_scale: pd.DataFrame,
    y_scale_bps: np.ndarray,
    yhat_scale_bps: np.ndarray,
    x_cal: pd.DataFrame,
    y_cal_bps: np.ndarray,
    yhat_cal_bps: np.ndarray,
    use_liquidity_buckets: bool = True,
    min_bucket_size: int = 25,
) -> ConformalCalibrationArtifact:
    """Fit scale model on `scale` split and conformal quantiles on `cal` split."""
    if len(x_scale) < 10:
        raise InsufficientCalibrationDataError(
            f"insufficient calibration data: scale split has only {len(x_scale)} samples (need >= 10)."
        )

    # 1. Fit base positive scale model on log(|residuals|) WITHOUT staleness features.
    resid_scale = np.abs(np.asarray(y_scale_bps, dtype=float) - np.asarray(yhat_scale_bps, dtype=float))
    log_resid = np.log(np.maximum(resid_scale, 2.0))
    base_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=25.0)),
        ]
    )
    base_pipe.fit(x_scale[list(BASE_SCALE_COLUMNS)], log_resid)

    raw_base = np.clip(np.exp(base_pipe.predict(x_scale[list(BASE_SCALE_COLUMNS)])), 5.0, 350.0)
    ratios = np.clip(resid_scale / raw_base, 0.25, 6.0)

    # 2. Fit non-decreasing staleness multiplier on `scale` split.
    days_scale = np.maximum(0.0, x_scale["days_since_last_trade"].to_numpy(dtype=float))
    iso = IsotonicRegression(increasing=True, y_min=1.0, y_max=4.0, out_of_bounds="clip")
    iso.fit(days_scale, np.maximum(1.0, ratios))

    cold_mask = x_scale["is_cold_start"].to_numpy(dtype=float) > 0.5
    cold_addon = 0.0
    if np.any(cold_mask):
        cold_ratio = float(np.median(ratios[cold_mask]))
        max_days_mult = float(np.max(iso.predict(days_scale)))
        cold_addon = max(0.0, cold_ratio - max_days_mult)

    # Training distribution stats for OOD flagging (strictly from x_train).
    train_vals = x_train[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    f_means = np.nanmean(train_vals, axis=0)
    f_stds = np.maximum(np.nanstd(train_vals, axis=0), 1e-3)

    temp_artifact = ConformalCalibrationArtifact(
        base_scale_pipeline=base_pipe,
        staleness_iso=iso,
        cold_start_multiplier_addon=cold_addon,
        global_quantiles={},
        bucket_quantiles={},
        feature_means=f_means,
        feature_stds=f_stds,
        n_calibration=len(x_cal),
        bucket_counts={},
    )

    # 3. Compute normalized nonconformity scores on `calibration` split.
    if len(x_cal) == 0:
        raise InsufficientCalibrationDataError("insufficient calibration data: 0 calibration samples.")

    sigma_cal = temp_artifact.predict_sigma(x_cal)
    scores_cal = np.abs(np.asarray(y_cal_bps, dtype=float) - np.asarray(yhat_cal_bps, dtype=float)) / sigma_cal

    global_q: dict[float, float] = {}
    for lvl in TARGET_LEVELS:
        global_q[lvl] = finite_sample_conformal_quantile(scores_cal, lvl)

    bucket_q: dict[str, dict[float, float]] = {}
    bucket_counts: dict[str, int] = {}
    if use_liquidity_buckets:
        buckets = np.array([liquidity_bucket_from_row(x_cal.iloc[i]) for i in range(len(x_cal))])
        for b_name in ("liquid", "moderate", "illiquid_or_cold"):
            mask = buckets == b_name
            cnt = int(np.sum(mask))
            bucket_counts[b_name] = cnt
            if cnt >= max(min_bucket_size, 19):
                bucket_q[b_name] = {
                    lvl: finite_sample_conformal_quantile(scores_cal[mask], lvl) for lvl in TARGET_LEVELS
                }

    temp_artifact.global_quantiles = global_q
    temp_artifact.bucket_quantiles = bucket_q
    temp_artifact.bucket_counts = bucket_counts
    return temp_artifact


def rolling_recalibrate_quantiles(
    artifact: ConformalCalibrationArtifact,
    x_recent: pd.DataFrame,
    y_recent_bps: np.ndarray,
    yhat_recent_bps: np.ndarray,
    window: int = 120,
    use_liquidity_buckets: bool = True,
    min_bucket_size: int = 25,
) -> ConformalCalibrationArtifact:
    """Update conformal quantiles using the most recent `window` observations (keeps scale model fixed)."""
    if len(x_recent) == 0:
        raise InsufficientCalibrationDataError("insufficient calibration data: empty rolling window.")
    tail_x = x_recent.iloc[-window:].reset_index(drop=True)
    tail_y = np.asarray(y_recent_bps[-window:], dtype=float)
    tail_yhat = np.asarray(yhat_recent_bps[-window:], dtype=float)

    sigma = artifact.predict_sigma(tail_x)
    scores = np.abs(tail_y - tail_yhat) / sigma

    global_q = {lvl: finite_sample_conformal_quantile(scores, lvl) for lvl in TARGET_LEVELS}
    bucket_q: dict[str, dict[float, float]] = {}
    bucket_counts: dict[str, int] = {}
    if use_liquidity_buckets:
        buckets = np.array([liquidity_bucket_from_row(tail_x.iloc[i]) for i in range(len(tail_x))])
        for b_name in ("liquid", "moderate", "illiquid_or_cold"):
            mask = buckets == b_name
            cnt = int(np.sum(mask))
            bucket_counts[b_name] = cnt
            if cnt >= max(min_bucket_size, 19):
                bucket_q[b_name] = {lvl: finite_sample_conformal_quantile(scores[mask], lvl) for lvl in TARGET_LEVELS}

    return ConformalCalibrationArtifact(
        base_scale_pipeline=artifact.base_scale_pipeline,
        staleness_iso=artifact.staleness_iso,
        cold_start_multiplier_addon=artifact.cold_start_multiplier_addon,
        global_quantiles=global_q,
        bucket_quantiles=bucket_q,
        feature_means=artifact.feature_means,
        feature_stds=artifact.feature_stds,
        n_calibration=len(tail_x),
        bucket_counts=bucket_counts,
        status="rolling_calibrated",
    )


def _compute_grade_and_warnings(
    feat_row: pd.Series,
    z_max: float,
    spread_95_halfwidth_bps: float,
    price_95_width: float,
    curve: NelsonSiegelCurve,
    tenor_years: float,
    base_flags: tuple[str, ...],
) -> tuple[str, list[str]]:
    flags = list(base_flags)
    is_cold = float(feat_row["is_cold_start"]) > 0.5
    days_stale = float(feat_row["days_since_last_trade"])
    unknown_rtg = float(feat_row["rating_is_unknown"]) > 0.5
    unseen_sec = float(feat_row["sector_is_unseen"]) > 0.5

    if is_cold:
        flags.append("COLD_START")
    elif days_stale > 30.0:
        flags.append("STALE_OBSERVATION")

    if unknown_rtg:
        flags.append("UNKNOWN_RATING")
    if unseen_sec:
        flags.append("UNSEEN_SECTOR")

    is_ood = bool(z_max > 4.5 or curve.is_extrapolated(tenor_years))
    if is_ood:
        flags.append("OUT_OF_DISTRIBUTION")

    is_wide = bool(spread_95_halfwidth_bps > 150.0 or price_95_width > 6.0)
    if is_wide:
        flags.append("WIDE_INTERVAL")

    needs_manual = is_cold or is_ood or is_wide or unknown_rtg or (days_stale > 90.0)
    if needs_manual:
        flags.append("MANUAL_REVIEW")

    # Deduplicate preserving deterministic order
    seen: set[str] = set()
    uniq_flags = [f for f in flags if not (f in seen or seen.add(f))]

    if is_ood or (is_cold and is_wide) or len([f for f in uniq_flags if f != "MANUAL_REVIEW"]) >= 3:
        grade = "D"
    elif is_cold or is_wide or unknown_rtg or days_stale > 60.0:
        grade = "C"
    elif days_stale > 14.0 or unseen_sec or "CALLABLE_PRICED_TO_WORST" in uniq_flags:
        grade = "B"
    else:
        grade = "A"

    return grade, uniq_flags


def build_valuation_outputs(
    bonds: list[BondReference],
    valuation_dates: list[date],
    curves: list[NelsonSiegelCurve],
    x_features: pd.DataFrame,
    yhat_spread_bps: np.ndarray,
    calibrator: ConformalCalibrationArtifact,
    is_synthetic: bool = True,
) -> list[ValuationOutput]:
    """Convert predicted spreads and conformal quantiles into full price/spread ValuationOutputs."""
    sigmas = calibrator.predict_sigma(x_features)
    z_maxes = calibrator.max_feature_zscore(x_features)
    outputs: list[ValuationOutput] = []

    for idx, (bond, val_date, curve) in enumerate(zip(bonds, valuation_dates, curves)):
        feat = x_features.iloc[idx]
        pred_bps = float(yhat_spread_bps[idx])
        sigma = float(sigmas[idx])
        bucket = liquidity_bucket_from_row(feat)
        q_map = calibrator.bucket_quantiles.get(bucket, calibrator.global_quantiles)

        terms = bond_ref_to_terms(bond)
        point_res = price_bond(terms, val_date, curve, spread=pred_bps / 10_000.0)

        # Safe lower spread bound to remain strictly inside compounding domain 1 + (z + s)/f > 0.
        comp_freq = 2 if bond.frequency == 0 else bond.frequency
        tenor_years = float(year_fraction(val_date, bond.maturity_date, "ACT/365F"))
        z_min = float(np.min(curve.zero_rate(np.array([0.25, max(0.25, tenor_years)]))))
        domain_min_bps = (-comp_freq * (1.0 + z_min / comp_freq) + 0.01) * 10_000.0

        intervals: dict[float, IntervalBounds] = {}
        for lvl in TARGET_LEVELS:
            half_width_bps = q_map[lvl] * sigma
            s_lo_bps = max(domain_min_bps, pred_bps - half_width_bps)
            s_hi_bps = max(s_lo_bps, pred_bps + half_width_bps)
            # Higher spread => lower dirty price.
            p_at_hi = price_bond(terms, val_date, curve, spread=s_hi_bps / 10_000.0).dirty_price
            p_at_lo = price_bond(terms, val_date, curve, spread=s_lo_bps / 10_000.0).dirty_price
            p_lower = min(p_at_hi, point_res.dirty_price, p_at_lo)
            p_upper = max(p_at_hi, point_res.dirty_price, p_at_lo)
            intervals[lvl] = IntervalBounds(
                level=lvl,
                spread_lower_bps=round(s_lo_bps, 4),
                spread_upper_bps=round(s_hi_bps, 4),
                price_lower=round(p_lower, 6),
                price_upper=round(p_upper, 6),
            )

        half_95 = q_map[0.95] * sigma
        width_p95 = intervals[0.95].price_upper - intervals[0.95].price_lower
        grade, flags = _compute_grade_and_warnings(
            feat_row=feat,
            z_max=float(z_maxes[idx]),
            spread_95_halfwidth_bps=half_95,
            price_95_width=width_p95,
            curve=curve,
            tenor_years=tenor_years,
            base_flags=point_res.warning_flags,
        )

        outputs.append(
            ValuationOutput(
                bond_id=bond.bond_id,
                valuation_date=val_date,
                point_clean_price=round(point_res.clean_price, 6),
                point_dirty_price=round(point_res.dirty_price, 6),
                accrued_interest=round(point_res.accrued_interest, 6),
                predicted_spread_bps=round(pred_bps, 4),
                interval_80=intervals[0.80],
                interval_90=intervals[0.90],
                interval_95=intervals[0.95],
                confidence_grade=grade,
                warning_flags=flags,
                is_synthetic=is_synthetic,
            )
        )

    return outputs

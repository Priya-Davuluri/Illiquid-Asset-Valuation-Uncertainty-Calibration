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
- Point-in-time adaptive recalibration & shift detection:
  At prediction date `val_date`, uses ONLY out-of-sample trades with `scale_end < trade_date < val_date`
  to detect regime shifts (`MARKET_SHIFT_DETECTED`) and optionally recalibrate quantiles on a
  trailing rolling window.

Important assumption:
Conformal coverage guarantees hold under exchangeability between calibration and test points.
Under market regime shifts (e.g., sudden credit spread widening), static empirical coverage can drop;
point-in-time rolling recalibration mitigates shift lag once recent post-shift trades are observed.
"""

from __future__ import annotations

import math
from bisect import bisect_left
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
from valuation.features import (
    FEATURE_COLUMNS,
    PointInTimeFeatureStore,
    SolvedTrade,
    bond_ref_to_terms,
)
from valuation.model import SpreadModel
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
    shift_baseline_q80: float = 1.5
    baseline_mkt_spread_bps: float = 150.0
    scale_end: date | None = None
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
    scale_end: date | None = None,
) -> ConformalCalibrationArtifact:
    """Fit scale model on `scale` split and conformal quantiles on `cal` split."""
    if len(x_scale) < 10:
        raise InsufficientCalibrationDataError(
            f"insufficient calibration data: scale split has only {len(x_scale)} samples (need >= 10)."
        )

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

    days_scale = np.maximum(0.0, x_scale["days_since_last_trade"].to_numpy(dtype=float))
    iso = IsotonicRegression(increasing=True, y_min=1.0, y_max=4.0, out_of_bounds="clip")
    iso.fit(days_scale, np.maximum(1.0, ratios))

    cold_mask = x_scale["is_cold_start"].to_numpy(dtype=float) > 0.5
    cold_addon = 0.0
    if np.any(cold_mask):
        cold_ratio = float(np.median(ratios[cold_mask]))
        max_days_mult = float(np.max(iso.predict(days_scale)))
        cold_addon = max(0.0, cold_ratio - max_days_mult)

    train_vals = x_train[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    f_means = np.nanmean(train_vals, axis=0)
    f_stds = np.maximum(np.nanstd(train_vals, axis=0), 1e-3)

    baseline_mkt = float(np.nanmedian(x_cal["comp_market_spread_bps"].to_numpy(dtype=float))) if len(x_cal) else 150.0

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
        baseline_mkt_spread_bps=baseline_mkt,
        scale_end=scale_end,
    )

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
    temp_artifact.shift_baseline_q80 = float(global_q[0.80])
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
        shift_baseline_q80=artifact.shift_baseline_q80,
        baseline_mkt_spread_bps=artifact.baseline_mkt_spread_bps,
        scale_end=artifact.scale_end,
        status="rolling_calibrated",
    )


@dataclass(frozen=True)
class AdaptiveConfig:
    """Settings for point-in-time market-shift detection and rolling recalibration.

    Defaults selected on separate tuning seeds (101, 102), never on evaluation seeds.
    """

    rolling_window: int = 60
    shift_window: int = 40
    min_adaptive_samples: int = 30
    shift_ratio_threshold: float = 1.50
    shift_mkt_jump_bps: float = 35.0
    use_liquidity_buckets: bool = True
    min_bucket_size: int = 25


def _prepare_post_scale_score_history(
    point_model: SpreadModel,
    calibrator: ConformalCalibrationArtifact,
    store: PointInTimeFeatureStore,
    solved_trades: list[SolvedTrade],
    min_date_exclusive: date | None,
) -> tuple[list[date], pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Compute historical out-of-sample trade scores using strictly point-in-time features."""
    eligible = [
        tr for tr in solved_trades
        if min_date_exclusive is None or tr.trade_date > min_date_exclusive
    ]
    eligible.sort(key=lambda t: (t.trade_date, t.trade_id))
    if not eligible:
        empty_df = pd.DataFrame(columns=list(FEATURE_COLUMNS))
        return [], empty_df, np.zeros(0), np.zeros(0), np.zeros(0)

    x_hist, y_hist, meta_hist = store.build_matrix_for_trades(eligible)
    if len(x_hist) == 0:
        return [], x_hist, np.zeros(0), np.zeros(0), np.zeros(0)
    yhat_hist = point_model.predict(x_hist)
    dates_hist = list(meta_hist["date"])
    return dates_hist, x_hist, y_hist, yhat_hist, calibrator.predict_sigma(x_hist)


def _compute_grade_and_warnings(
    feat_row: pd.Series,
    z_max: float,
    spread_95_halfwidth_bps: float,
    price_95_width: float,
    curve: NelsonSiegelCurve,
    tenor_years: float,
    base_flags: tuple[str, ...],
    market_shift_detected: bool = False,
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

    if market_shift_detected:
        flags.append("MARKET_SHIFT_DETECTED")

    needs_manual = is_cold or is_ood or is_wide or unknown_rtg or market_shift_detected or (days_stale > 90.0)
    if needs_manual:
        flags.append("MANUAL_REVIEW")

    seen: set[str] = set()
    uniq_flags = [f for f in flags if not (f in seen or seen.add(f))]

    if is_ood or (is_cold and is_wide) or len([f for f in uniq_flags if f != "MANUAL_REVIEW"]) >= 3:
        grade = "D"
    elif is_cold or is_wide or unknown_rtg or market_shift_detected or days_stale > 60.0:
        grade = "C"
    elif days_stale > 14.0 or unseen_sec or "CALLABLE_PRICED_TO_WORST" in uniq_flags:
        grade = "B"
    else:
        grade = "A"

    return grade, uniq_flags


def _build_single_output(
    bond: BondReference,
    val_date: date,
    curve: NelsonSiegelCurve,
    feat: pd.Series,
    pred_bps: float,
    sigma: float,
    z_max: float,
    calibrator: ConformalCalibrationArtifact,
    market_shift_detected: bool,
    is_synthetic: bool,
) -> ValuationOutput:
    bucket = liquidity_bucket_from_row(feat)
    q_map = calibrator.bucket_quantiles.get(bucket, calibrator.global_quantiles)

    terms = bond_ref_to_terms(bond)
    point_res = price_bond(terms, val_date, curve, spread=pred_bps / 10_000.0)

    comp_freq = 2 if bond.frequency == 0 else bond.frequency
    tenor_years = float(year_fraction(val_date, bond.maturity_date, "ACT/365F"))
    z_min = float(np.min(curve.zero_rate(np.array([0.25, max(0.25, tenor_years)]))))
    domain_min_bps = (-comp_freq * (1.0 + z_min / comp_freq) + 0.01) * 10_000.0

    intervals: dict[float, IntervalBounds] = {}
    for lvl in TARGET_LEVELS:
        half_width_bps = q_map[lvl] * sigma
        s_lo_bps = max(domain_min_bps, pred_bps - half_width_bps)
        s_hi_bps = max(s_lo_bps, pred_bps + half_width_bps)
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
        z_max=z_max,
        spread_95_halfwidth_bps=half_95,
        price_95_width=width_p95,
        curve=curve,
        tenor_years=tenor_years,
        base_flags=point_res.warning_flags,
        market_shift_detected=market_shift_detected,
    )

    return ValuationOutput(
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


def build_valuation_outputs(
    bonds: list[BondReference],
    valuation_dates: list[date],
    curves: list[NelsonSiegelCurve],
    x_features: pd.DataFrame,
    yhat_spread_bps: np.ndarray,
    calibrator: ConformalCalibrationArtifact,
    is_synthetic: bool = True,
    market_shift_flags: list[bool] | None = None,
) -> list[ValuationOutput]:
    """Convert predicted spreads and static conformal quantiles into ValuationOutputs."""
    sigmas = calibrator.predict_sigma(x_features)
    z_maxes = calibrator.max_feature_zscore(x_features)
    outputs: list[ValuationOutput] = []

    for idx, (bond, val_date, curve) in enumerate(zip(bonds, valuation_dates, curves)):
        shift_flag = market_shift_flags[idx] if market_shift_flags is not None else False
        outputs.append(
            _build_single_output(
                bond=bond,
                val_date=val_date,
                curve=curve,
                feat=x_features.iloc[idx],
                pred_bps=float(yhat_spread_bps[idx]),
                sigma=float(sigmas[idx]),
                z_max=float(z_maxes[idx]),
                calibrator=calibrator,
                market_shift_detected=shift_flag,
                is_synthetic=is_synthetic,
            )
        )
    return outputs


def build_valuation_outputs_point_in_time(
    bonds: list[BondReference],
    valuation_dates: list[date],
    curves: list[NelsonSiegelCurve],
    x_features: pd.DataFrame,
    yhat_spread_bps: np.ndarray,
    point_model: SpreadModel,
    calibrator: ConformalCalibrationArtifact,
    store: PointInTimeFeatureStore,
    solved_trades: list[SolvedTrade],
    adaptive: bool = True,
    config: AdaptiveConfig | None = None,
    is_synthetic: bool = True,
) -> list[ValuationOutput]:
    """Price and calibrate requests using strictly pre-valuation historical outcomes.

    For each unique `val_date`, inspects ONLY out-of-sample trades with
    `scale_end < trade_date < val_date` to:
    1. Detect market regime shifts (`MARKET_SHIFT_DETECTED`), and
    2. When `adaptive=True` and enough recent outcomes exist, recalibrate conformal quantiles
       over the trailing `rolling_window` before `val_date`.
    """
    cfg = config or AdaptiveConfig()
    if len(bonds) == 0:
        return []

    dates_hist, x_hist, y_hist, yhat_hist, sigma_hist = _prepare_post_scale_score_history(
        point_model=point_model,
        calibrator=calibrator,
        store=store,
        solved_trades=solved_trades,
        min_date_exclusive=calibrator.scale_end,
    )
    scores_hist = np.abs(y_hist - yhat_hist) / sigma_hist if len(y_hist) else np.zeros(0)

    sigmas_req = calibrator.predict_sigma(x_features)
    z_maxes_req = calibrator.max_feature_zscore(x_features)

    # Cache per-date shift detection & adaptive calibrator to avoid redundant work.
    per_date_state: dict[date, tuple[ConformalCalibrationArtifact, bool]] = {}
    for val_date in sorted(set(valuation_dates)):
        end_idx = bisect_left(dates_hist, val_date)
        shift_detected = False

        if end_idx >= max(20, cfg.shift_window // 2):
            s_start = max(0, end_idx - cfg.shift_window)
            recent_scores = scores_hist[s_start:end_idx]
            recent_q80 = float(np.quantile(recent_scores, 0.80))
            recent_mkt_med = float(np.median(y_hist[s_start:end_idx]))
            score_jumped = recent_q80 >= cfg.shift_ratio_threshold * calibrator.shift_baseline_q80
            spread_jumped = (recent_mkt_med - calibrator.baseline_mkt_spread_bps) >= cfg.shift_mkt_jump_bps
            shift_detected = bool(score_jumped or spread_jumped)

        active_cal = calibrator
        if adaptive and end_idx >= cfg.min_adaptive_samples:
            w_start = max(0, end_idx - cfg.rolling_window)
            try:
                active_cal = rolling_recalibrate_quantiles(
                    artifact=calibrator,
                    x_recent=x_hist.iloc[w_start:end_idx],
                    y_recent_bps=y_hist[w_start:end_idx],
                    yhat_recent_bps=yhat_hist[w_start:end_idx],
                    window=cfg.rolling_window,
                    use_liquidity_buckets=cfg.use_liquidity_buckets,
                    min_bucket_size=cfg.min_bucket_size,
                )
            except InsufficientCalibrationDataError:
                active_cal = calibrator

        per_date_state[val_date] = (active_cal, shift_detected)

    outputs: list[ValuationOutput] = []
    for idx, (bond, val_date, curve) in enumerate(zip(bonds, valuation_dates, curves)):
        active_cal, shift_detected = per_date_state[val_date]
        outputs.append(
            _build_single_output(
                bond=bond,
                val_date=val_date,
                curve=curve,
                feat=x_features.iloc[idx],
                pred_bps=float(yhat_spread_bps[idx]),
                sigma=float(sigmas_req[idx]),
                z_max=float(z_maxes_req[idx]),
                calibrator=active_cal,
                market_shift_detected=shift_detected,
                is_synthetic=is_synthetic,
            )
        )
    return outputs

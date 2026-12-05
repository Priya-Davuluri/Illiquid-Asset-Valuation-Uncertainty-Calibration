"""Spread prediction models and chronological train/scale/cal/test splitting.

Models:
1. RatingTenorMedianModel (baseline A)
2. RidgeSpreadModel (baseline B)
3. MonotonicLightGBMModel (Huber/L2 gradient boosted trees with rating monotonicity)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Protocol

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from valuation.features import FEATURE_COLUMNS, SolvedTrade


class SpreadModel(Protocol):
    """Common interface for spread prediction models (outputs spread in bps)."""

    name: str

    def fit(self, x: pd.DataFrame, y_bps: np.ndarray) -> "SpreadModel": ...

    def predict(self, x: pd.DataFrame) -> np.ndarray: ...


def _tenor_bucket(tenor_years: float) -> str:
    if tenor_years < 3.0:
        return "0-3y"
    if tenor_years < 7.0:
        return "3-7y"
    if tenor_years < 15.0:
        return "7-15y"
    return "15y+"


class RatingTenorMedianModel:
    """Baseline A: hierarchical median spread by (rating_ordinal, tenor_bucket)."""

    name = "rating_tenor_median"

    def __init__(self) -> None:
        self._cell_medians: dict[tuple[int, str], float] = {}
        self._rating_medians: dict[int, float] = {}
        self._global_median: float = 150.0

    def fit(self, x: pd.DataFrame, y_bps: np.ndarray) -> "RatingTenorMedianModel":
        if len(y_bps) == 0:
            raise ValueError("Cannot fit RatingTenorMedianModel on empty training set.")
        y_arr = np.asarray(y_bps, dtype=float)
        self._global_median = float(np.median(y_arr))

        df = pd.DataFrame(
            {
                "rating": x["rating_ordinal"].astype(int).to_numpy(),
                "bucket": [_tenor_bucket(float(t)) for t in x["tenor_years"].to_numpy()],
                "y": y_arr,
            }
        )
        self._rating_medians = {int(k): float(v) for k, v in df.groupby("rating")["y"].median().items()}
        self._cell_medians = {
            (int(r), str(b)): float(v)
            for (r, b), v in df.groupby(["rating", "bucket"])["y"].median().items()
        }
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        preds = np.empty(len(x), dtype=float)
        ratings = x["rating_ordinal"].astype(int).to_numpy()
        tenors = x["tenor_years"].to_numpy()
        for i, (r, t) in enumerate(zip(ratings, tenors)):
            b = _tenor_bucket(float(t))
            val = self._cell_medians.get((int(r), b))
            if val is None:
                val = self._rating_medians.get(int(r), self._global_median)
            preds[i] = val
        return preds


class RidgeSpreadModel:
    """Baseline B: standardized Ridge regression over point-in-time features."""

    name = "ridge_regression"

    def __init__(self, alpha: float = 15.0) -> None:
        self.alpha = alpha
        self._feature_cols = list(FEATURE_COLUMNS)
        self._pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=alpha)),
            ]
        )

    def fit(self, x: pd.DataFrame, y_bps: np.ndarray) -> "RidgeSpreadModel":
        if len(y_bps) == 0:
            raise ValueError("Cannot fit RidgeSpreadModel on empty training set.")
        self._pipeline.fit(x[self._feature_cols], np.asarray(y_bps, dtype=float))
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        preds = self._pipeline.predict(x[self._feature_cols])
        return np.asarray(preds, dtype=float)


class MonotonicLightGBMModel:
    """Primary model: LightGBM regressor with strict rating_ordinal monotonic constraint (+1)."""

    name = "monotonic_lightgbm"

    def __init__(
        self,
        seed: int = 42,
        objective: str = "huber",
        n_estimators: int = 220,
        learning_rate: float = 0.05,
        num_leaves: int = 23,
        min_child_samples: int = 12,
        subsample: float = 0.9,
        colsample_bytree: float = 0.9,
    ) -> None:
        self.seed = seed
        self.objective = objective
        self._feature_cols = list(FEATURE_COLUMNS)
        # Enforce +1 monotonicity on rating_ordinal and rating-dependent comparable spreads
        # so worsening a bond's rating end-to-end never lowers predicted spread.
        monotone_cols = {
            "rating_ordinal",
            "rating_is_unknown",
            "comp_rating_spread_bps",
            "comp_rating_sector_spread_bps",
            "last_observed_spread_bps",
            "rolling_mean_spread_90d_bps",
        }
        constraints = [1 if col in monotone_cols else 0 for col in self._feature_cols]
        self._model = lgb.LGBMRegressor(
            objective=objective,
            alpha=45.0,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            subsample=subsample,
            subsample_freq=1,
            colsample_bytree=colsample_bytree,
            monotone_constraints=constraints,
            random_state=seed,
            deterministic=True,
            n_jobs=1,
            verbose=-1,
        )

    def fit(self, x: pd.DataFrame, y_bps: np.ndarray) -> "MonotonicLightGBMModel":
        if len(y_bps) == 0:
            raise ValueError("Cannot fit MonotonicLightGBMModel on empty training set.")
        self._model.fit(x[self._feature_cols], np.asarray(y_bps, dtype=float))
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        preds = self._model.predict(x[self._feature_cols])
        return np.asarray(preds, dtype=float)


@dataclass(frozen=True)
class TimeSplits:
    """Chronological non-overlapping splits for training, scale-fit, conformal calibration, and test."""

    train_trades: list[SolvedTrade]
    scale_trades: list[SolvedTrade]
    cal_trades: list[SolvedTrade]
    test_trades: list[SolvedTrade]
    train_end: date
    scale_end: date
    cal_end: date


def time_ordered_split(
    trades: list[SolvedTrade],
    train_frac: float = 0.50,
    scale_frac: float = 0.15,
    cal_frac: float = 0.15,
) -> TimeSplits:
    """Split trades strictly chronologically into train, scale, calibration, and test windows."""
    if not trades:
        raise ValueError("Cannot split empty trade list.")
    if train_frac + scale_frac + cal_frac >= 1.0:
        raise ValueError("train_frac + scale_frac + cal_frac must be < 1.0.")

    ordered = sorted(trades, key=lambda t: (t.trade_date, t.trade_id))
    unique_dates = sorted({t.trade_date for t in ordered})
    if len(unique_dates) < 4:
        raise ValueError(f"Need at least 4 distinct trade dates for 4-way time split, got {len(unique_dates)}.")

    n_dates = len(unique_dates)
    i1 = max(1, int(round(n_dates * train_frac)))
    i2 = max(i1 + 1, int(round(n_dates * (train_frac + scale_frac))))
    i3 = max(i2 + 1, int(round(n_dates * (train_frac + scale_frac + cal_frac))))
    i3 = min(i3, n_dates - 1)

    train_end = unique_dates[i1 - 1]
    scale_end = unique_dates[i2 - 1]
    cal_end = unique_dates[i3 - 1]

    train_tr = [t for t in ordered if t.trade_date <= train_end]
    scale_tr = [t for t in ordered if train_end < t.trade_date <= scale_end]
    cal_tr = [t for t in ordered if scale_end < t.trade_date <= cal_end]
    test_tr = [t for t in ordered if t.trade_date > cal_end]

    return TimeSplits(
        train_trades=train_tr,
        scale_trades=scale_tr,
        cal_trades=cal_tr,
        test_trades=test_tr,
        train_end=train_end,
        scale_end=scale_end,
        cal_end=cal_end,
    )


def regression_metrics(y_true_bps: np.ndarray, y_pred_bps: np.ndarray) -> dict[str, float]:
    """Compute MAE and RMSE in bps (returns NaN if slice is empty)."""
    if len(y_true_bps) == 0:
        return {"n": 0.0, "mae_bps": float("nan"), "rmse_bps": float("nan")}
    err = np.asarray(y_pred_bps, dtype=float) - np.asarray(y_true_bps, dtype=float)
    return {
        "n": float(len(err)),
        "mae_bps": float(np.mean(np.abs(err))),
        "rmse_bps": float(np.sqrt(np.mean(err * err))),
    }

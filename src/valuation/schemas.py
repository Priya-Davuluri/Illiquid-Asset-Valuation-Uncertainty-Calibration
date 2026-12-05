"""Pydantic v2 data schemas for bonds, curves, trades, valuation outputs, and rejects."""

from __future__ import annotations

from datetime import date
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from valuation.daycount import DayCountConvention, normalize_day_count

RATING_ORDER: tuple[str, ...] = ("AAA", "AA", "A", "BBB", "BB", "B")
RATING_TO_ORDINAL: dict[str, int] = {r: i for i, r in enumerate(RATING_ORDER)}
KNOWN_SECTORS: tuple[str, ...] = (
    "Financials",
    "Energy",
    "Industrials",
    "Utilities",
    "Technology",
    "Healthcare",
)
SENIORITY_ORDER: tuple[str, ...] = ("Secured", "Senior Unsecured", "Subordinated")


class StrictBaseModel(BaseModel):
    """Base model disallowing NaN/Inf floats and stripping string whitespace."""

    model_config = ConfigDict(
        allow_inf_nan=False,
        str_strip_whitespace=True,
        extra="ignore",
    )


class BondReference(StrictBaseModel):
    """Reference term-sheet and credit metadata for a fixed-income instrument."""

    bond_id: str = Field(min_length=1)
    issue_date: date
    maturity_date: date
    coupon_rate: float = Field(ge=0.0, le=1.0)
    frequency: int = 2
    day_count: str = DayCountConvention.THIRTY_360_US.value
    rating: str = "UNKNOWN"
    sector: str = "UNKNOWN"
    seniority: str = "Senior Unsecured"
    issue_size: float = Field(gt=0.0)
    is_callable: bool = False
    call_date: date | None = None
    call_price: float | None = Field(default=None, gt=0.0)
    face_value: float = Field(default=100.0, gt=0.0)
    eom: bool = True
    business_day_convention: str = "NONE"
    raw_rating: str | None = None

    @field_validator("frequency")
    @classmethod
    def _check_frequency(cls, v: int) -> int:
        if v not in (0, 1, 2, 4):
            raise ValueError(f"frequency must be 0, 1, 2, or 4, got {v}.")
        return v

    @field_validator("day_count")
    @classmethod
    def _check_day_count(cls, v: str) -> str:
        return normalize_day_count(v).value

    @field_validator("rating", mode="before")
    @classmethod
    def _normalize_rating(cls, v: Any) -> str:
        if v is None:
            return "UNKNOWN"
        s = str(v).strip().upper()
        if s in ("", "NONE", "NAN", "NULL", "NR", "WR", "N/A"):
            return "UNKNOWN"
        if s in RATING_TO_ORDINAL:
            return s
        # Unknown/unsupported rating string (e.g. CCC, D) maps to UNKNOWN rather than crashing.
        return "UNKNOWN"

    @field_validator("sector", mode="before")
    @classmethod
    def _normalize_sector(cls, v: Any) -> str:
        if v is None:
            return "UNKNOWN"
        s = str(v).strip()
        if s.upper() in ("", "NONE", "NAN", "NULL", "N/A"):
            return "UNKNOWN"
        return s

    @field_validator("seniority", mode="before")
    @classmethod
    def _normalize_seniority(cls, v: Any) -> str:
        if v is None:
            return "Senior Unsecured"
        s = str(v).strip()
        return s if s else "Senior Unsecured"

    @model_validator(mode="after")
    def _check_dates_and_callable(self) -> "BondReference":
        if self.maturity_date <= self.issue_date:
            raise ValueError(
                f"maturity_date ({self.maturity_date}) must be strictly after issue_date ({self.issue_date})."
            )
        if self.is_callable:
            if self.call_date is None or self.call_price is None:
                raise ValueError(
                    "CALLABLE_UNSUPPORTED: callable bond is missing call_date or call_price."
                )
            if self.call_date <= self.issue_date or self.call_date > self.maturity_date:
                raise ValueError(
                    f"call_date ({self.call_date}) must lie in (issue_date, maturity_date]."
                )
        return self


class CurvePoint(StrictBaseModel):
    """Single point on a government zero-coupon curve."""

    curve_date: date
    tenor_years: float = Field(gt=0.0, le=100.0)
    zero_rate: float = Field(ge=-0.20, le=1.0)


class TradeObservation(StrictBaseModel):
    """Observed secondary-market bond trade."""

    trade_id: str = Field(min_length=1)
    bond_id: str = Field(min_length=1)
    trade_date: date
    clean_price: float = Field(gt=0.0)
    dirty_price: float | None = Field(default=None, gt=0.0)
    trade_size: float = Field(default=1_000_000.0, gt=0.0)
    observed_spread: float | None = Field(default=None, ge=-0.50, le=5.0)


class ValuationRequest(StrictBaseModel):
    """Request to value a bond on a specific valuation_date."""

    bond_id: str = Field(min_length=1)
    valuation_date: date


class IntervalBounds(StrictBaseModel):
    """Confidence interval bounds for spread (bps) and dirty price."""

    level: float
    spread_lower_bps: float
    spread_upper_bps: float
    price_lower: float
    price_upper: float


class ValuationOutput(StrictBaseModel):
    """Fixed output schema per priced bond."""

    bond_id: str
    valuation_date: date
    point_clean_price: float
    point_dirty_price: float
    accrued_interest: float
    predicted_spread_bps: float
    interval_80: IntervalBounds
    interval_90: IntervalBounds
    interval_95: IntervalBounds
    confidence_grade: str
    warning_flags: list[str] = Field(default_factory=list)
    is_synthetic: bool = True


class RejectRecord(StrictBaseModel):
    """Record describing a rejected input row with explicit failure reason."""

    row_index: int
    entity_type: str
    record_id: str | None = None
    reason: str
    raw_data: dict[str, Any] = Field(default_factory=dict)

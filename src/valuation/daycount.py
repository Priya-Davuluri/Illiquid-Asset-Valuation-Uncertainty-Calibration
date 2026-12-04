"""Fixed-income day-count conventions and year-fraction calculations.

Supported conventions:
- 30/360 US (SIA/NASD bond basis)
- 30E/360 (Eurobond basis)
- ACT/360
- ACT/365F
- ACT/ACT ICMA
"""

from __future__ import annotations

import calendar
from datetime import date, timedelta
from enum import Enum


class DayCountConvention(str, Enum):
    """Canonical day-count conventions."""

    THIRTY_360_US = "30/360 US"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ICMA = "ACT/ACT ICMA"


_ALIASES: dict[str, DayCountConvention] = {
    "30/360 US": DayCountConvention.THIRTY_360_US,
    "30/360": DayCountConvention.THIRTY_360_US,
    "30U/360": DayCountConvention.THIRTY_360_US,
    "30E/360": DayCountConvention.THIRTY_E_360,
    "ACT/360": DayCountConvention.ACT_360,
    "ACT/365F": DayCountConvention.ACT_365F,
    "ACT/365": DayCountConvention.ACT_365F,
    "ACT/ACT ICMA": DayCountConvention.ACT_ACT_ICMA,
    "ACT/ACT": DayCountConvention.ACT_ACT_ICMA,
}


def normalize_day_count(convention: str | DayCountConvention) -> DayCountConvention:
    """Normalize a day-count string or enum into a DayCountConvention."""
    if isinstance(convention, DayCountConvention):
        return convention
    key = convention.strip().upper()
    if key in _ALIASES:
        return _ALIASES[key]
    raise ValueError(f"Unsupported day-count convention: {convention!r}")


def _is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == calendar.monthrange(d.year, 2)[1]


def add_months(d: date, months: int, eom: bool = True) -> date:
    """Shift a date by `months` calendar months, preserving end-of-month if `eom` is True."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    last_dom = calendar.monthrange(year, month)[1]
    if eom and d.day == calendar.monthrange(d.year, d.month)[1]:
        day = last_dom
    else:
        day = min(d.day, last_dom)
    return date(year, month, day)


def _days_30_360_us(start: date, end: date) -> int:
    d1, m1, y1 = start.day, start.month, start.year
    d2, m2, y2 = end.day, end.month, end.year

    feb_eom1 = _is_last_day_of_feb(start)
    feb_eom2 = _is_last_day_of_feb(end)

    if feb_eom1 and feb_eom2:
        d2 = 30
    if feb_eom1:
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30

    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def _days_30e_360(start: date, end: date) -> int:
    d1 = 30 if start.day == 31 else start.day
    d2 = 30 if end.day == 31 else end.day
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def _act_act_icma_fraction(
    start: date,
    end: date,
    frequency: int,
    ref_start: date | None = None,
    ref_end: date | None = None,
) -> float:
    if frequency not in (1, 2, 4):
        raise ValueError(f"ACT/ACT ICMA requires frequency in (1, 2, 4), got {frequency}.")

    # Fast path when the entire interval fits inside a single reference coupon period.
    if ref_start is not None and ref_end is not None:
        if ref_end <= ref_start:
            raise ValueError("ref_end must be strictly after ref_start for ACT/ACT ICMA.")
        if start >= ref_start and end <= ref_end:
            return (end - start).days / (frequency * (ref_end - ref_start).days)

    # Walk nominal coupon periods of length (12 // frequency) months anchored at `end` (or `ref_end`).
    step_months = 12 // frequency
    anchor = ref_end if ref_end is not None else end
    eom = anchor.day == calendar.monthrange(anchor.year, anchor.month)[1]

    # Build period boundaries backward until <= start.
    boundaries = [anchor]
    k = 1
    while boundaries[-1] > start:
        boundaries.append(add_months(anchor, -k * step_months, eom=eom))
        k += 1
    boundaries.reverse()

    # Extend forward if anchor < end.
    k_fwd = 1
    while boundaries[-1] < end:
        boundaries.append(add_months(anchor, k_fwd * step_months, eom=eom))
        k_fwd += 1

    total = 0.0
    for p_start, p_end in zip(boundaries[:-1], boundaries[1:]):
        seg_start = max(start, p_start)
        seg_end = min(end, p_end)
        if seg_end > seg_start:
            period_days = (p_end - p_start).days
            total += (seg_end - seg_start).days / (frequency * period_days)
    return total


def year_fraction(
    start: date,
    end: date,
    convention: str | DayCountConvention,
    frequency: int = 2,
    ref_start: date | None = None,
    ref_end: date | None = None,
) -> float:
    """Compute the year fraction between `start` and `end` under the given convention."""
    if end < start:
        raise ValueError(f"end date {end} cannot precede start date {start}.")
    if end == start:
        return 0.0

    conv = normalize_day_count(convention)
    if conv == DayCountConvention.THIRTY_360_US:
        return _days_30_360_us(start, end) / 360.0
    if conv == DayCountConvention.THIRTY_E_360:
        return _days_30e_360(start, end) / 360.0
    if conv == DayCountConvention.ACT_360:
        return (end - start).days / 360.0
    if conv == DayCountConvention.ACT_365F:
        return (end - start).days / 365.0
    if conv == DayCountConvention.ACT_ACT_ICMA:
        return _act_act_icma_fraction(start, end, frequency=frequency, ref_start=ref_start, ref_end=ref_end)
    raise ValueError(f"Unhandled day-count convention: {conv}")


def adjust_business_day(
    d: date,
    convention: str = "NONE",
    holidays: set[date] | None = None,
) -> date:
    """Adjust a date for weekends (and optional holidays) under a stated convention.

    Supported conventions:
    - NONE / UNADJUSTED: return `d` unchanged.
    - FOLLOWING: roll forward to the next business day.
    - MODIFIED_FOLLOWING: roll forward unless that crosses a month boundary, else roll backward.
    """
    conv = convention.strip().upper()
    if conv in ("NONE", "UNADJUSTED"):
        return d

    holiday_set = holidays or set()

    def is_business_day(day: date) -> bool:
        return day.weekday() < 5 and day not in holiday_set

    if is_business_day(d):
        return d

    if conv == "FOLLOWING":
        cur = d
        while not is_business_day(cur):
            cur += timedelta(days=1)
        return cur

    if conv == "MODIFIED_FOLLOWING":
        cur = d
        while not is_business_day(cur):
            cur += timedelta(days=1)
        if cur.month != d.month:
            cur = d
            while not is_business_day(cur):
                cur -= timedelta(days=1)
        return cur

    raise ValueError(f"Unsupported business-day convention: {convention!r}")

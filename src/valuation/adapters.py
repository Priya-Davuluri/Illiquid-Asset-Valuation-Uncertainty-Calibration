"""Configurable CSV/JSON input adapters with row-level validation and rejects logging."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import ValidationError

from valuation.curve import NelsonSiegelCurve, fit_nelson_siegel
from valuation.schemas import (
    BondReference,
    CurvePoint,
    RejectRecord,
    TradeObservation,
    ValuationOutput,
    ValuationRequest,
)


@dataclass(frozen=True)
class ColumnMapping:
    """Maps arbitrary external/grader column names into canonical schema names."""

    bonds: dict[str, str] = field(default_factory=dict)
    curves: dict[str, str] = field(default_factory=dict)
    trades: dict[str, str] = field(default_factory=dict)
    requests: dict[str, str] = field(default_factory=dict)


def _clean_cell(val: Any) -> Any:
    """Normalize pandas NaN/NaT/None and non-finite strings into safe Python values."""
    if val is None:
        return None
    if isinstance(val, float):
        if math.isnan(val):
            return None
        return val
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(val, str):
        s = val.strip()
        if s == "" or s.lower() in ("nan", "null", "none"):
            return None
        if s.lower() in ("inf", "+inf", "infinity", "+infinity"):
            return float("inf")
        if s.lower() in ("-inf", "-infinity"):
            return float("-inf")
        return s
    return val


def _sanitize_row(raw: dict[str, Any], rename_map: dict[str, str]) -> dict[str, Any]:
    mapped: dict[str, Any] = {}
    for k, v in raw.items():
        canon = rename_map.get(str(k).strip(), str(k).strip())
        mapped[canon] = _clean_cell(v)
    return mapped


def read_records(path: str | Path) -> list[dict[str, Any]]:
    """Read CSV or JSON file into a list of raw dictionaries, handling empty files safely."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")
    if file_path.stat().st_size == 0:
        return []

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        try:
            df = pd.read_csv(file_path, keep_default_na=True, na_values=["", "NA", "N/A", "null", "NULL"])
        except pd.errors.EmptyDataError:
            return []
        if df.empty:
            return []
        return df.to_dict(orient="records")

    if suffix == ".json":
        text = file_path.read_text(encoding="utf-8").strip()
        if not text:
            return []
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [dict(item) for item in parsed]
        if isinstance(parsed, dict):
            if "records" in parsed and isinstance(parsed["records"], list):
                return [dict(item) for item in parsed["records"]]
            return [parsed]
        raise ValueError(f"Unsupported JSON root structure in {file_path}: expected list or object.")

    raise ValueError(f"Unsupported file format {suffix!r} for {file_path}; expected .csv or .json.")


def _parse_bool(val: Any) -> Any:
    if isinstance(val, bool) or val is None:
        return val
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if val in (0, 1):
            return bool(val)
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes", "y"):
            return True
        if low in ("false", "0", "no", "n"):
            return False
    return val


def load_bonds(
    path: str | Path,
    mapping: ColumnMapping | None = None,
) -> tuple[list[BondReference], list[RejectRecord]]:
    """Load and validate bond reference records, routing invalid/duplicate rows to rejects."""
    col_map = mapping.bonds if mapping else {}
    raw_rows = read_records(path)
    valid: list[BondReference] = []
    rejects: list[RejectRecord] = []
    seen_ids: set[str] = set()

    for idx, raw in enumerate(raw_rows):
        row = _sanitize_row(raw, col_map)
        if "rating" in row:
            row["raw_rating"] = None if row["rating"] is None else str(row["rating"])
        if "is_callable" in row:
            row["is_callable"] = _parse_bool(row["is_callable"])
        if "eom" in row and row["eom"] is not None:
            row["eom"] = _parse_bool(row["eom"])

        try:
            bond = BondReference.model_validate(row)
        except ValidationError as exc:
            rejects.append(
                RejectRecord(
                    row_index=idx,
                    entity_type="bond",
                    record_id=None if row.get("bond_id") is None else str(row.get("bond_id")),
                    reason="; ".join(err["msg"] for err in exc.errors()),
                    raw_data={k: (None if v is None else str(v)) for k, v in row.items()},
                )
            )
            continue

        if bond.bond_id in seen_ids:
            rejects.append(
                RejectRecord(
                    row_index=idx,
                    entity_type="bond",
                    record_id=bond.bond_id,
                    reason=f"DUPLICATE_BOND_ID: duplicate bond_id {bond.bond_id!r}.",
                    raw_data={k: (None if v is None else str(v)) for k, v in row.items()},
                )
            )
            continue

        seen_ids.add(bond.bond_id)
        valid.append(bond)

    return valid, rejects


def load_trades(
    path: str | Path,
    mapping: ColumnMapping | None = None,
) -> tuple[list[TradeObservation], list[RejectRecord]]:
    """Load and validate secondary-market trades, routing invalid/duplicate rows to rejects."""
    col_map = mapping.trades if mapping else {}
    raw_rows = read_records(path)
    valid: list[TradeObservation] = []
    rejects: list[RejectRecord] = []
    seen_ids: set[str] = set()

    for idx, raw in enumerate(raw_rows):
        row = _sanitize_row(raw, col_map)
        try:
            trade = TradeObservation.model_validate(row)
        except ValidationError as exc:
            rejects.append(
                RejectRecord(
                    row_index=idx,
                    entity_type="trade",
                    record_id=None if row.get("trade_id") is None else str(row.get("trade_id")),
                    reason="; ".join(err["msg"] for err in exc.errors()),
                    raw_data={k: (None if v is None else str(v)) for k, v in row.items()},
                )
            )
            continue

        if trade.trade_id in seen_ids:
            rejects.append(
                RejectRecord(
                    row_index=idx,
                    entity_type="trade",
                    record_id=trade.trade_id,
                    reason=f"DUPLICATE_TRADE_ID: duplicate trade_id {trade.trade_id!r}.",
                    raw_data={k: (None if v is None else str(v)) for k, v in row.items()},
                )
            )
            continue

        seen_ids.add(trade.trade_id)
        valid.append(trade)

    return valid, rejects


def load_curves(
    path: str | Path,
    mapping: ColumnMapping | None = None,
) -> tuple[dict[date, NelsonSiegelCurve], list[RejectRecord]]:
    """Load curve points by date and fit a NelsonSiegelCurve per valuation date."""
    col_map = mapping.curves if mapping else {}
    raw_rows = read_records(path)
    grouped: dict[date, list[tuple[float, float]]] = {}
    rejects: list[RejectRecord] = []

    for idx, raw in enumerate(raw_rows):
        row = _sanitize_row(raw, col_map)
        try:
            pt = CurvePoint.model_validate(row)
        except ValidationError as exc:
            rejects.append(
                RejectRecord(
                    row_index=idx,
                    entity_type="curve_point",
                    record_id=None if row.get("curve_date") is None else str(row.get("curve_date")),
                    reason="; ".join(err["msg"] for err in exc.errors()),
                    raw_data={k: (None if v is None else str(v)) for k, v in row.items()},
                )
            )
            continue
        grouped.setdefault(pt.curve_date, []).append((pt.tenor_years, pt.zero_rate))

    curves: dict[date, NelsonSiegelCurve] = {}
    for c_date, pts in sorted(grouped.items()):
        tenors = [p[0] for p in pts]
        zeros = [p[1] for p in pts]
        try:
            curves[c_date] = fit_nelson_siegel(tenors, zeros)
        except ValueError as exc:
            rejects.append(
                RejectRecord(
                    row_index=-1,
                    entity_type="curve_date",
                    record_id=str(c_date),
                    reason=f"CURVE_FIT_FAILED: {exc}",
                    raw_data={"curve_date": str(c_date), "n_points": len(pts)},
                )
            )

    return curves, rejects


def load_valuation_requests(
    path: str | Path,
    mapping: ColumnMapping | None = None,
) -> tuple[list[ValuationRequest], list[RejectRecord]]:
    """Load valuation requests (bond_id + valuation_date), logging invalid rows to rejects."""
    col_map = mapping.requests if mapping else {}
    raw_rows = read_records(path)
    valid: list[ValuationRequest] = []
    rejects: list[RejectRecord] = []

    for idx, raw in enumerate(raw_rows):
        row = _sanitize_row(raw, col_map)
        try:
            req = ValuationRequest.model_validate(row)
        except ValidationError as exc:
            rejects.append(
                RejectRecord(
                    row_index=idx,
                    entity_type="valuation_request",
                    record_id=None if row.get("bond_id") is None else str(row.get("bond_id")),
                    reason="; ".join(err["msg"] for err in exc.errors()),
                    raw_data={k: (None if v is None else str(v)) for k, v in row.items()},
                )
            )
            continue
        valid.append(req)

    return valid, rejects


def write_outputs(path: str | Path, outputs: list[ValuationOutput]) -> None:
    """Write valuation outputs to CSV or JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()

    if suffix == ".json":
        payload = [item.model_dump(mode="json") for item in outputs]
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return

    if suffix == ".csv":
        flat_rows = []
        for item in outputs:
            flat_rows.append(
                {
                    "bond_id": item.bond_id,
                    "valuation_date": item.valuation_date.isoformat(),
                    "point_clean_price": item.point_clean_price,
                    "point_dirty_price": item.point_dirty_price,
                    "accrued_interest": item.accrued_interest,
                    "predicted_spread_bps": item.predicted_spread_bps,
                    "spread_80_lower_bps": item.interval_80.spread_lower_bps,
                    "spread_80_upper_bps": item.interval_80.spread_upper_bps,
                    "price_80_lower": item.interval_80.price_lower,
                    "price_80_upper": item.interval_80.price_upper,
                    "spread_90_lower_bps": item.interval_90.spread_lower_bps,
                    "spread_90_upper_bps": item.interval_90.spread_upper_bps,
                    "price_90_lower": item.interval_90.price_lower,
                    "price_90_upper": item.interval_90.price_upper,
                    "spread_95_lower_bps": item.interval_95.spread_lower_bps,
                    "spread_95_upper_bps": item.interval_95.spread_upper_bps,
                    "price_95_lower": item.interval_95.price_lower,
                    "price_95_upper": item.interval_95.price_upper,
                    "confidence_grade": item.confidence_grade,
                    "warning_flags": "|".join(item.warning_flags),
                    "is_synthetic": item.is_synthetic,
                }
            )
        cols = [
            "bond_id",
            "valuation_date",
            "point_clean_price",
            "point_dirty_price",
            "accrued_interest",
            "predicted_spread_bps",
            "spread_80_lower_bps",
            "spread_80_upper_bps",
            "price_80_lower",
            "price_80_upper",
            "spread_90_lower_bps",
            "spread_90_upper_bps",
            "price_90_lower",
            "price_90_upper",
            "spread_95_lower_bps",
            "spread_95_upper_bps",
            "price_95_lower",
            "price_95_upper",
            "confidence_grade",
            "warning_flags",
            "is_synthetic",
        ]
        pd.DataFrame(flat_rows, columns=cols).to_csv(out_path, index=False)
        return

    raise ValueError(f"Unsupported output extension {suffix!r}; expected .csv or .json.")


def write_rejects(path: str | Path, rejects: list[RejectRecord]) -> None:
    """Write rejected records to JSON or CSV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()
    if suffix == ".json":
        payload = [r.model_dump(mode="json") for r in rejects]
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return
    if suffix == ".csv":
        rows = [
            {
                "row_index": r.row_index,
                "entity_type": r.entity_type,
                "record_id": r.record_id or "",
                "reason": r.reason,
                "raw_data": json.dumps(r.raw_data),
            }
            for r in rejects
        ]
        pd.DataFrame(rows, columns=["row_index", "entity_type", "record_id", "reason", "raw_data"]).to_csv(
            out_path, index=False
        )
        return
    raise ValueError(f"Unsupported rejects extension {suffix!r}; expected .csv or .json.")

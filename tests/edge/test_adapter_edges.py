"""Edge-case tests for adapters and Pydantic validation (malformed, empty, duplicates, NaN)."""

from __future__ import annotations

import json
from pathlib import Path

from valuation.adapters import load_bonds, load_curves, load_trades, load_valuation_requests


def test_empty_files_and_single_row(tmp_path: Path) -> None:
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    bonds, rej = load_bonds(empty_csv)
    assert bonds == [] and rej == []

    header_only = tmp_path / "header_only.csv"
    header_only.write_text("bond_id,issue_date,maturity_date,coupon_rate,issue_size\n", encoding="utf-8")
    bonds2, rej2 = load_bonds(header_only)
    assert bonds2 == [] and rej2 == []

    empty_json = tmp_path / "empty.json"
    empty_json.write_text("[]", encoding="utf-8")
    trades, t_rej = load_trades(empty_json)
    assert trades == [] and t_rej == []

    one_row = tmp_path / "one.csv"
    one_row.write_text(
        "bond_id,issue_date,maturity_date,coupon_rate,issue_size\n"
        "ONE-1,2024-01-01,2029-01-01,0.05,100000000\n",
        encoding="utf-8",
    )
    b_one, r_one = load_bonds(one_row)
    assert len(b_one) == 1 and r_one == []


def test_missing_unknown_rating_and_unseen_sector_accepted(tmp_path: Path) -> None:
    csv_file = tmp_path / "edge_cats.csv"
    csv_file.write_text(
        "bond_id,issue_date,maturity_date,coupon_rate,issue_size,rating,sector\n"
        "UNK-RTG,2024-01-01,2029-01-01,0.05,100000000,,Aerospace\n"
        "CCC-RTG,2024-01-01,2029-01-01,0.08,100000000,CCC,SpaceTech\n",
        encoding="utf-8",
    )
    bonds, rejects = load_bonds(csv_file)
    assert rejects == []
    assert len(bonds) == 2
    assert bonds[0].rating == "UNKNOWN"
    assert bonds[0].sector == "Aerospace"
    assert bonds[1].rating == "UNKNOWN"
    assert bonds[1].sector == "SpaceTech"


def test_invalid_rows_nan_inf_duplicates_wrong_types_routed_to_rejects(tmp_path: Path) -> None:
    mixed_json = tmp_path / "mixed_bonds.json"
    # Note: JSON allows string "NaN" / "inf" or wrong types; valid row should still survive.
    rows = [
        {
            "bond_id": "VALID-1",
            "issue_date": "2024-01-15",
            "maturity_date": "2029-01-15",
            "coupon_rate": 0.06,
            "issue_size": 100_000_000,
            "rating": "BBB",
            "sector": "Financials",
        },
        {
            "bond_id": "VALID-1",  # duplicate ID
            "issue_date": "2024-01-15",
            "maturity_date": "2029-01-15",
            "coupon_rate": 0.06,
            "issue_size": 100_000_000,
        },
        {
            "bond_id": "BAD-NAN",
            "issue_date": "2024-01-15",
            "maturity_date": "2029-01-15",
            "coupon_rate": "NaN",
            "issue_size": 100_000_000,
        },
        {
            "bond_id": "BAD-INF",
            "issue_date": "2024-01-15",
            "maturity_date": "2029-01-15",
            "coupon_rate": 0.05,
            "issue_size": "inf",
        },
        {
            "bond_id": "BAD-TYPE",
            "issue_date": "not-a-date",
            "maturity_date": "2029-01-15",
            "coupon_rate": "not-a-float",
            "issue_size": 100_000_000,
        },
        {
            "bond_id": "BAD-CALLABLE",
            "issue_date": "2024-01-15",
            "maturity_date": "2029-01-15",
            "coupon_rate": 0.06,
            "issue_size": 100_000_000,
            "is_callable": True,
        },
    ]
    mixed_json.write_text(json.dumps(rows), encoding="utf-8")
    valid, rejects = load_bonds(mixed_json)
    assert [b.bond_id for b in valid] == ["VALID-1"]
    assert len(rejects) == 5
    reasons = " | ".join(r.reason for r in rejects)
    assert "DUPLICATE_BOND_ID" in reasons
    assert "CALLABLE_UNSUPPORTED" in reasons

    # Curve points with NaN / insufficient points rejected without crash
    bad_curves = tmp_path / "curves.csv"
    bad_curves.write_text(
        "curve_date,tenor_years,zero_rate\n"
        "2025-01-02,1.0,0.04\n"
        "2025-01-02,2.0,nan\n",
        encoding="utf-8",
    )
    curves, c_rej = load_curves(bad_curves)
    assert curves == {}
    assert len(c_rej) == 2  # 1 NaN point + 1 CURVE_FIT_FAILED for only 1 valid point

    # Bad request row rejected while good request row kept
    bad_reqs = tmp_path / "reqs.csv"
    bad_reqs.write_text("bond_id,valuation_date\n,2025-01-02\nVALID-1,2025-01-02\n", encoding="utf-8")
    reqs, r_rej = load_valuation_requests(bad_reqs)
    assert len(reqs) == 1 and len(r_rej) == 1

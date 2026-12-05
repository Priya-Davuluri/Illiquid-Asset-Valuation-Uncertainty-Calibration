"""Unit tests for Pydantic v2 schemas, column mapping adapters, and synthetic generation."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from valuation.adapters import (
    ColumnMapping,
    load_bonds,
    load_curves,
    load_trades,
    load_valuation_requests,
    write_outputs,
    write_rejects,
)
from valuation.schemas import IntervalBounds, RejectRecord, ValuationOutput
from valuation.synthetic import generate_synthetic_dataset, save_synthetic_dataset


def test_column_mapping_and_csv_json_adapters(tmp_path: Path) -> None:
    bonds_csv = tmp_path / "custom_bonds.csv"
    bonds_csv.write_text(
        "cusip,issued,mat,cpn,freq,dc,rtg,sec,sen,amt,callable\n"
        "B-100,2023-01-15,2028-01-15,0.055,2,ACT/365F,A,Technology,Senior Unsecured,250000000,false\n",
        encoding="utf-8",
    )
    mapping = ColumnMapping(
        bonds={
            "cusip": "bond_id",
            "issued": "issue_date",
            "mat": "maturity_date",
            "cpn": "coupon_rate",
            "freq": "frequency",
            "dc": "day_count",
            "rtg": "rating",
            "sec": "sector",
            "sen": "seniority",
            "amt": "issue_size",
            "callable": "is_callable",
        }
    )
    bonds, rejects = load_bonds(bonds_csv, mapping=mapping)
    assert len(rejects) == 0
    assert len(bonds) == 1
    assert bonds[0].bond_id == "B-100"
    assert bonds[0].rating == "A"

    # JSON valuation requests loading
    reqs_json = tmp_path / "reqs.json"
    reqs_json.write_text(
        json.dumps([{"bond_id": "B-100", "valuation_date": "2025-06-02"}]),
        encoding="utf-8",
    )
    reqs, req_rej = load_valuation_requests(reqs_json)
    assert len(req_rej) == 0
    assert len(reqs) == 1
    assert reqs[0].valuation_date == date(2025, 6, 2)


def test_synthetic_save_and_reload_round_trip(tmp_path: Path) -> None:
    ds = generate_synthetic_dataset(seed=7, n_bonds=20, n_business_days=60, stress_days=15, n_requests=10)
    paths = save_synthetic_dataset(ds, tmp_path)

    bonds, b_rej = load_bonds(paths["bonds"])
    curves, c_rej = load_curves(paths["curves"])
    trades, t_rej = load_trades(paths["trades"])
    reqs, r_rej = load_valuation_requests(paths["requests"])

    assert not b_rej and not c_rej and not t_rej and not r_rej
    assert len(bonds) == 20
    assert len(curves) == 60
    assert len(trades) == len(ds.trades)
    assert len(reqs) == 10


def test_write_outputs_and_rejects(tmp_path: Path) -> None:
    out = ValuationOutput(
        bond_id="B-1",
        valuation_date=date(2025, 5, 1),
        point_clean_price=98.5,
        point_dirty_price=99.7,
        accrued_interest=1.2,
        predicted_spread_bps=145.0,
        interval_80=IntervalBounds(level=0.80, spread_lower_bps=125.0, spread_upper_bps=165.0, price_lower=97.8, price_upper=99.2),
        interval_90=IntervalBounds(level=0.90, spread_lower_bps=115.0, spread_upper_bps=175.0, price_lower=97.4, price_upper=99.6),
        interval_95=IntervalBounds(level=0.95, spread_lower_bps=105.0, spread_upper_bps=185.0, price_lower=97.0, price_upper=100.0),
        confidence_grade="B",
        warning_flags=["STALE_OBSERVATION"],
        is_synthetic=True,
    )
    csv_path = tmp_path / "out.csv"
    json_path = tmp_path / "out.json"
    rej_path = tmp_path / "rejects.json"
    write_outputs(csv_path, [out])
    write_outputs(json_path, [out])
    write_rejects(rej_path, [RejectRecord(row_index=0, entity_type="bond", record_id="BAD", reason="test")])

    assert csv_path.exists() and "B-1" in csv_path.read_text(encoding="utf-8")
    assert json_path.exists() and "STALE_OBSERVATION" in json_path.read_text(encoding="utf-8")
    assert rej_path.exists() and "BAD" in rej_path.read_text(encoding="utf-8")

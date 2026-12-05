"""Edge-case tests for CLI predict: unknown column names, bad rows, and empty files."""

from __future__ import annotations

import json
from pathlib import Path

from valuation.cli import main


def test_cli_predict_unknown_columns_bad_rows_and_empty_files(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    model_path = tmp_path / "model.pkl"
    assert main(["generate", "--output-dir", str(data_dir), "--seed", "14", "--n-bonds", "45", "--n-days", "120", "--stress-days", "20", "--n-requests", "10"]) == 0
    assert main(["train", "--data-dir", str(data_dir), "--model-out", str(model_path), "--seed", "14"]) == 0

    # 1. Empty CSV input -> exits 0 and writes empty output + rejects without crash
    empty_in = tmp_path / "empty_in.csv"
    empty_in.write_text("", encoding="utf-8")
    empty_out = tmp_path / "empty_out.csv"
    empty_rej = tmp_path / "empty_rej.json"
    assert main([
        "predict",
        "--input", str(empty_in),
        "--output", str(empty_out),
        "--bonds", str(data_dir / "bonds.csv"),
        "--curves", str(data_dir / "curves.csv"),
        "--trades", str(data_dir / "trades.csv"),
        "--model", str(model_path),
        "--rejects", str(empty_rej),
    ]) == 0
    assert empty_out.exists()
    assert json.loads(empty_rej.read_text(encoding="utf-8")) == []

    # 2. Unknown column names via mapping-file + mix of valid, unknown bond_id, matured bond, and malformed row
    mapping_file = tmp_path / "mapping.json"
    mapping_file.write_text(
        json.dumps({"requests": {"cusip_id": "bond_id", "as_of": "valuation_date"}}),
        encoding="utf-8",
    )
    bonds_text = (data_dir / "bonds.csv").read_text(encoding="utf-8").splitlines()
    first_bond_id = bonds_text[1].split(",")[0]
    first_maturity = bonds_text[1].split(",")[2]

    mixed_in = tmp_path / "grader_requests.csv"
    mixed_in.write_text(
        "cusip_id,as_of\n"
        f"{first_bond_id},2024-06-14\n"
        "MISSING-BOND-999,2024-06-14\n"
        f"{first_bond_id},{first_maturity}\n"
        "BAD-DATE-BOND,not-a-date\n",
        encoding="utf-8",
    )
    mixed_out = tmp_path / "mixed_out.json"
    mixed_rej = tmp_path / "mixed_rej.json"
    assert main([
        "predict",
        "--input", str(mixed_in),
        "--output", str(mixed_out),
        "--bonds", str(data_dir / "bonds.csv"),
        "--curves", str(data_dir / "curves.csv"),
        "--trades", str(data_dir / "trades.csv"),
        "--model", str(model_path),
        "--rejects", str(mixed_rej),
        "--mapping-file", str(mapping_file),
    ]) == 0

    priced = json.loads(mixed_out.read_text(encoding="utf-8"))
    rejects = json.loads(mixed_rej.read_text(encoding="utf-8"))
    assert len(priced) == 1 and priced[0]["bond_id"] == first_bond_id
    assert len(rejects) == 3
    reasons = " | ".join(r["reason"] for r in rejects)
    assert "UNKNOWN_BOND_ID" in reasons
    assert "MATURED_BOND" in reasons

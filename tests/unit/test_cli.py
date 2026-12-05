"""Unit tests for the full CLI workflow: generate, train, predict, evaluate, and demo."""

from __future__ import annotations

import json
from pathlib import Path

from valuation.cli import main


def test_cli_generate_train_predict_evaluate_round_trip(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    model_path = tmp_path / "model.pkl"
    out_csv = tmp_path / "preds.csv"
    out_json = tmp_path / "preds.json"
    eval_dir = tmp_path / "eval"

    assert main(["generate", "--output-dir", str(data_dir), "--seed", "12", "--n-bonds", "45", "--n-days", "120", "--stress-days", "20", "--n-requests", "15"]) == 0
    assert (data_dir / "bonds.csv").exists()

    assert main(["train", "--data-dir", str(data_dir), "--model-out", str(model_path), "--seed", "12"]) == 0
    assert model_path.exists()

    assert main([
        "predict",
        "--input", str(data_dir / "valuation_requests.csv"),
        "--output", str(out_csv),
        "--bonds", str(data_dir / "bonds.csv"),
        "--curves", str(data_dir / "curves.csv"),
        "--trades", str(data_dir / "trades.csv"),
        "--model", str(model_path),
    ]) == 0
    assert out_csv.exists()
    assert "point_dirty_price" in out_csv.read_text(encoding="utf-8")

    assert main([
        "predict",
        "--input", str(data_dir / "valuation_requests.csv"),
        "--output", str(out_json),
        "--bonds", str(data_dir / "bonds.csv"),
        "--curves", str(data_dir / "curves.csv"),
        "--trades", str(data_dir / "trades.csv"),
        "--model", str(model_path),
        "--no-adaptive",
    ]) == 0
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(parsed) == 15

    assert main(["evaluate", "--seed", "12", "--n-bonds", "55", "--n-days", "120", "--stress-days", "20", "--n-requests", "15", "--output-dir", str(eval_dir)]) == 0
    assert (eval_dir / "eval_summary.json").exists()

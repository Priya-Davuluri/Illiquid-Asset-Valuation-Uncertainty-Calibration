"""End-to-end Streamlit AppTest verification for src/valuation/ui.py (run inside yubi-problem2-ui)."""

from __future__ import annotations

from pathlib import Path
from streamlit.testing.v1 import AppTest


def main() -> None:
    ui_path = Path(__file__).resolve().parents[1] / "src" / "valuation" / "ui.py"
    at = AppTest.from_file(str(ui_path), default_timeout=60)
    at.run()
    assert not at.exception, f"Initial UI load failed: {at.exception}"

    # 1. Test Tab 1 Single Bond Valuation (valid cold-start unknown-rating bond)
    at.text_input[0].set_value("UI-COLD-NR").run()
    # Submit form in Tab 1
    form_btns = [b for b in at.button if "Price Bond" in b.label]
    assert len(form_btns) == 1
    form_btns[0].click().run()
    assert not at.exception, f"Single bond pricing failed: {at.exception}"
    metrics = {m.label: m.value for m in at.metric}
    print("SINGLE_BOND_METRICS:", metrics)
    assert "Clean Price" in metrics and "Dirty Price" in metrics and "Confidence Grade" in metrics

    # 2. Verify batch CSV upload logic directly via run_predict_pipeline (valid + bad rows + empty file)
    import json
    import tempfile
    from valuation.cli import run_predict_pipeline
    from valuation.ui import SAMPLE_DIR, UI_MODEL_PATH

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        # Valid + bad rows (unknown bond_id, empty bond_id, matured bond)
        mixed_csv = tmp / "mixed.csv"
        mixed_csv.write_text(
            "bond_id,valuation_date\n"
            "SYN-0001,2025-11-15\n"
            "MISSING-999,2025-11-15\n"
            ",2025-11-15\n",
            encoding="utf-8",
        )
        n_ok, n_bad = run_predict_pipeline(
            input_path=mixed_csv,
            output_path=tmp / "out.csv",
            model_path=UI_MODEL_PATH,
            bonds_path=SAMPLE_DIR / "bonds.csv",
            curves_path=SAMPLE_DIR / "curves.csv",
            trades_path=SAMPLE_DIR / "trades.csv",
            rejects_path=tmp / "rej.json",
            adaptive=True,
        )
        print("MIXED_CSV_RESULT:", {"priced": n_ok, "rejected": n_bad})
        assert n_ok == 1 and n_bad == 2
        rej = json.loads((tmp / "rej.json").read_text(encoding="utf-8"))
        print("MIXED_CSV_REJECTS:", [r["reason"] for r in rej])

        # Empty file
        empty_csv = tmp / "empty.csv"
        empty_csv.write_text("", encoding="utf-8")
        n_e_ok, n_e_bad = run_predict_pipeline(
            input_path=empty_csv,
            output_path=tmp / "e_out.csv",
            model_path=UI_MODEL_PATH,
            bonds_path=SAMPLE_DIR / "bonds.csv",
            curves_path=SAMPLE_DIR / "curves.csv",
            trades_path=SAMPLE_DIR / "trades.csv",
            rejects_path=tmp / "e_rej.json",
            adaptive=True,
        )
        print("EMPTY_CSV_RESULT:", {"priced": n_e_ok, "rejected": n_e_bad})
        assert n_e_ok == 0 and n_e_bad == 0


if __name__ == "__main__":
    main()

"""Unit tests for Phase 7 subgroup evaluation, SVG calibration plot, and benchmarks."""

from __future__ import annotations

from pathlib import Path

from valuation.evaluate import evaluate_synthetic_pipeline, render_calibration_svg
from valuation.synthetic import generate_synthetic_dataset


def test_evaluate_subgroups_and_svg_plot(tmp_path: Path) -> None:
    ds = generate_synthetic_dataset(seed=22, n_bonds=55, n_business_days=140, stress_days=20, n_requests=20)
    res = evaluate_synthetic_pipeline(ds, seed=22, include_subgroups=True)
    assert "by_rating_adaptive" in res and "by_liquidity_adaptive" in res
    assert res["conformal_adaptive"]["overall"]["n"] > 0

    svg_path = render_calibration_svg(
        {
            "Static (Normal)": [(0.80, 0.81), (0.90, 0.90), (0.95, 0.94)],
            "Adaptive (Stress)": [(0.80, 0.78), (0.90, 0.88), (0.95, 0.93)],
        },
        tmp_path / "cal.svg",
    )
    content = svg_path.read_text(encoding="utf-8")
    assert content.startswith("<svg") and "Adaptive (Stress)" in content

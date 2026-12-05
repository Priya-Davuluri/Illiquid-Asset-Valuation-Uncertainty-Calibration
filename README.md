# Illiquid Fixed-Income Asset Valuation & Uncertainty Calibration

Yubi Engineering Campus Challenge — Problem 2.

> **Synthetic Data Notice**: All default datasets, sample files, and benchmark metrics in this repository are **100% synthetic** (`src/valuation/synthetic.py`). No live market quotes, Kaggle data, or licensed third-party spread indices are bundled or required.

---

## Quick Start (One-Command Execution)

```bash
make run
```

Equivalent raw Docker commands (for machines without `make`):

```bash
docker build -t yubi-problem2:latest .
docker run --rm --network none yubi-problem2:latest
```

Other Make targets:
- `make test` — Run the full 42-test suite (unit, edge, Hypothesis invariants) offline inside Docker.
- `make benchmark` — Run heavy Phase 7 subgroup, calibration SVG, and latency/throughput benchmarks into `outputs/`.
- `make ui` — Build `Dockerfile.ui` (`requirements-ui.lock`) and launch the optional Streamlit UI at `http://localhost:8501` (does not alter or slow down `make run`).

> **Clean `make run` Timings**: Measured from scratch (including base image pull) at **`2m15.993s` (`2m16s`)** and **`2m41.853s` (`2m42s`)** on a fresh clone over ~`0.8–1.0 MB/s` Wi-Fi.

---

## Architecture & Execution Flow

```text
  [Input CSV / JSON] ──► [adapters.py (ColumnMapping) + schemas.py (Pydantic v2)]
                                    │
                       ┌────────────┴────────────┐
                       ▼                         ▼
                [RejectRecord]            [Valid Bonds / Curves / Trades / Requests]
              (rejects.json/csv)                 │
                                                 ▼
                            [curve.py (Nelson-Siegel) + cashflows.py + daycount.py]
                                                 │
                                                 ▼
                            [features.py (Strict Point-in-Time: trade_date < val_date)]
                                                 │
                                                 ▼
                            [model.py (Monotonic LightGBM + Median/Ridge Baselines)]
                                                 │
                                                 ▼
                            [uncertainty.py (Scale sigma(x) * Normalized Split Conformal)]
                                                 │
                                                 ▼
                            [pricing.py (Brent Inversion & Spread-to-Price Bounds)]
                                                 │
                                                 ▼
                            [ValuationOutput (Clean/Dirty Price, 80/90/95% Intervals, Grade, Flags)]
```

### Execution Flow (`make run` -> `valuation.cli demo`)
1. Runs the quick invariant test suite (`tests/invariants/` pricing, model monotonicity/anti-leakage, synthetic invariants).
2. Generates a deterministic synthetic universe (`seed=2026`, 80 bonds, 300 business days with a 40-day stress regime).
3. Splits history strictly chronologically (`50%` train, `15%` scale-fit, `15%` conformal calibration, `20%` test) and trains Monotonic LightGBM + the conformal uncertainty calibrator.
4. Prices valuation requests with point-in-time adaptive recalibration and market-shift detection (`outputs/predictions.csv`, `outputs/rejects.json`).
5. Evaluates baselines vs. LightGBM and static vs. adaptive coverage (`outputs/eval_summary.json`).

---

## CLI Commands

- `python -m valuation.cli demo [--output-dir outputs]`
- `python -m valuation.cli generate [--output-dir DIR --seed SEED --n-bonds N --n-days D --stress-days S --n-requests R]`
- `python -m valuation.cli train [--data-dir data/sample --model-out outputs/model_bundle.pkl --seed 42 --mapping-file map.json]`
- `python -m valuation.cli predict --input FILE --output FILE [--bonds FILE --curves FILE --trades FILE --model PATH --rejects FILE --mapping-file map.json --adaptive/--no-adaptive]`
- `python -m valuation.cli evaluate [--seed 42 --n-bonds 120 --n-days 300 --stress-days 45 --n-requests 60 --output-dir outputs]`

---

## Input Formats, Column Mapping & Output Schema

### Input Formats (`.csv` or `.json`)
- **Bonds (`bonds.csv`)**: `bond_id, issue_date, maturity_date, coupon_rate, frequency, day_count, rating, sector, seniority, issue_size, is_callable, call_date, call_price, face_value`.
- **Curves (`curves.csv`)**: `curve_date, tenor_years, zero_rate` (decimal, e.g., `0.045`).
- **Trades (`trades.csv`)**: `trade_id, bond_id, trade_date, clean_price, dirty_price, trade_size`.
- **Requests (`valuation_requests.csv`)**: `bond_id, valuation_date` (or self-contained inline bond columns + `valuation_date`).

### Unknown Grader Schema Mapping (`--mapping-file`)
Pass a JSON file mapping external column headers to canonical schema names:
```json
{
  "bonds": {"cusip": "bond_id", "cpn": "coupon_rate", "mat_dt": "maturity_date"},
  "requests": {"cusip": "bond_id", "as_of": "valuation_date"}
}
```
Invalid rows (`NaN`, `Inf`, wrong types, duplicates, matured bonds, missing call schedule) are logged to `rejects.json`/`.csv` with an explicit `reason` while valid rows are still priced. Empty files exit cleanly with empty outputs.

### Fixed Output Schema (`ValuationOutput`)
- **CSV columns**: `bond_id, valuation_date, point_clean_price, point_dirty_price, accrued_interest, predicted_spread_bps, spread_80_lower_bps, spread_80_upper_bps, price_80_lower, price_80_upper, spread_90_lower_bps, spread_90_upper_bps, price_90_lower, price_90_upper, spread_95_lower_bps, spread_95_upper_bps, price_95_lower, price_95_upper, confidence_grade, warning_flags, is_synthetic`.
- **JSON**: Array of nested `ValuationOutput` objects (`interval_80`, `interval_90`, `interval_95`, `confidence_grade` in `A..D`, `warning_flags`).

---

## Folder Guide

- `src/valuation/` — Core modules (`daycount.py`, `cashflows.py`, `curve.py`, `pricing.py`, `schemas.py`, `adapters.py`, `synthetic.py`, `features.py`, `model.py`, `uncertainty.py`, `evaluate.py`, `cli.py`).
- `tests/{unit,edge,invariants}/` — Unit tests, edge-case tests, and Hypothesis property/invariant tests.
- `data/sample/` — Small committed synthetic CSVs (`188 KB` total).
- `data/raw/` — Git-ignored directory for optional manual downloads.
- `scripts/` — Sample generation (`generate_sample.py`), model comparison (`compare_models.py`), conformal evaluation (`evaluate_conformal.py`), and Phase 7 benchmarks (`run_benchmarks.py`).
- `docs/AI_LOG.md` — Transparent audit log of AI tools used and real bugs fixed.
- `SUBMISSION.md` — Concise technical report (`<= 800` words) for defense review.

---

## Modeling Conventions & Limitations

1. **Zero-Curve Extrapolation**: `NelsonSiegelCurve` clamps $t \le 0$ to $\beta_0 + \beta_1$ and smoothly asymptotes to $\beta_0$ as $t \to \infty$ (flagging `OUT_OF_DISTRIBUTION` when $t$ exceeds fitted support).
2. **Callable Bonds**: Callable bonds with `call_date`/`call_price` are approximated via deterministic price-to-worst (`CALLABLE_PRICED_TO_WORST`, ignoring option-volatility value); callable bonds missing call terms are rejected (`CALLABLE_UNSUPPORTED`).
3. **Conformal Exchangeability & Stress Shift**: Split conformal guarantees marginal coverage only under exchangeability. Under sudden credit-spread widening, static 95% coverage drops sharply (measured at `55.5%` on `seed=42` stress and `48.0%` across 5 seeds). Adaptive rolling recalibration recovers stress coverage (`92.4%` on `seed=42`; `93.1%` across 5 seeds) at the cost of wider intervals (`~257–432 bps`) and a `~1–2` week adaptation lag; high-beta `B`-rated bonds still lag (`81.5%` vs `95%` target).
4. **Shift Detector False-Positive Rate**: `AdaptiveConfig` (`shift_ratio_threshold=1.50`, `shift_mkt_jump_bps=35.0`, chosen on separate tuning seeds `101, 102` with `4.6%` normal trigger rate) triggers `MARKET_SHIFT_DETECTED` on `20.9%` of normal observations across the 5 evaluation seeds due to normal AR(1) factor swings.

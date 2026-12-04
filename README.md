# Illiquid Fixed-Income Asset Valuation & Uncertainty Calibration

Yubi Engineering Campus Challenge — Problem 2.

## Quick Start (One-Command Execution)

```bash
make run
```

Equivalent raw Docker commands (for machines without `make`):

```bash
docker build -t yubi-problem2:latest .
docker run --rm --network none yubi-problem2:latest
```

Run the automated test suite inside Docker:

```bash
make test
# Or without make:
docker run --rm --network none yubi-problem2:latest pytest -q
```

> **Runtime Note**: `make run` executes offline (`--network none`) without API keys or external logins. Currently at **Phase 1** (project skeleton, pinned dependencies, and container setup).

## Architecture & Execution Flow

```text
  [Input CSV/JSON] --> [adapters.py + schemas.py] --> (Valid / Rejects)
                                |
                                v
  [Gov Curve] --> [curve.py (Nelson-Siegel)]
                                |
                                v
  [Cashflows & Day Count] --> [features.py] --> [model.py (LightGBM + Baselines)]
                                                        |
                                                        v
  [Outputs + Warnings] <-- [pricing.py] <-- [uncertainty.py (Split Conformal)]
```

## CLI Commands (Planned & Active)

- `python -m valuation.cli demo` — Run end-to-end demonstration (Phase 1 placeholder currently active).
- `python -m valuation.cli generate` — Generate seeded synthetic evaluation data (Phase 3).
- `python -m valuation.cli train` — Fit spread model and conformal uncertainty calibrator (Phase 6).
- `python -m valuation.cli predict --input FILE --output FILE` — Price bonds and write calibrated intervals + rejects (Phase 6).
- `python -m valuation.cli evaluate` — Run accuracy, coverage, stress-shift, and latency benchmarks (Phase 7).

## Repository Structure

- `src/valuation/` — Modular fixed-income math, adapters, ML, conformal calibration, and CLI.
- `tests/{unit,edge,invariants}/` — Unit, edge-case, and Hypothesis property/invariant tests.
- `data/sample/` — Small committed synthetic datasets.
- `data/raw/` — Git-ignored directory for optional manual downloads.
- `scripts/` — Data preparation and benchmark utilities.
- `docs/AI_LOG.md` — Transparent log of AI tool usage and real mistakes/fixes.
- `SUBMISSION.md` — Technical report (<= 800 words) for defense review.

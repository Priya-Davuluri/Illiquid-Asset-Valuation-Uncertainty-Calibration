# Data Sources & Provenance

> **Runtime Rule**: `make run` and all automated tests run **100% offline** using deterministic synthetic data (`src/valuation/synthetic.py`) and small committed synthetic sample files in `data/sample/`. No API keys, Kaggle logins, or third-party downloads are required at runtime.

## 1. Synthetic Dataset (Primary)
- **Source**: 100% **SYNTHETIC** data generated deterministically by `src/valuation/synthetic.py` (`seed=2026`).
- **Location**: `data/sample/` (`bonds.csv`, `curves.csv`, `trades.csv`, `valuation_requests.csv`).
- **Regeneration Command**:
  ```bash
  python -m scripts.generate_sample
  ```
- **Contents**: 60 synthetic corporate bonds (ratings `AAA`–`B`, mixed liquidity tiers including cold-start bonds and callable bonds with call schedules), 504 business days (~2 years) of Nelson-Siegel government curves including a 60-day stress regime, sparse historical trades, and 40 valuation requests.
- **Important Note**: All metrics produced on these files reflect **synthetic** data, not live market quotes.

## 2. Optional Real Government Curve (FRED US Treasury Constant Maturity)
- **Source**: Federal Reserve Economic Data (FRED), US Treasury Constant Maturity par yields (`DGS1MO`, `DGS3MO`, `DGS6MO`, `DGS1`, `DGS2`, `DGS3`, `DGS5`, `DGS7`, `DGS10`, `DGS20`, `DGS30`).
- **URL**: https://fred.stlouisfed.org/series/DGS10 (pattern for each series)
- **Access Date**: _Not downloaded (optional Phase 8 skipped)._
- **Licence Note**: US Treasury / Federal Reserve public data; do **not** commit FRED ICE BofA corporate spread indices (third-party licensed).

## 3. Optional Real Corporate Bond Trades (Kaggle Benchmark Bond Trade Price Challenge)
- **Source**: Kaggle "Benchmark Bond Trade Price Challenge" (US corporate bonds).
- **URL**: https://www.kaggle.com/c/benchmark-bond-trade-price-challenge/data
- **Access Date**: _Skipped per project scope._
- **Licence Note**: Never committed to git (`data/raw/` is git-ignored).

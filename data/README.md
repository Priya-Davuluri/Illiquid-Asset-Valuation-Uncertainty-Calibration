# Data Sources & Provenance

> **Runtime Rule**: `make run` and all automated tests run **100% offline** using deterministic synthetic data (`src/valuation/synthetic.py`) and small committed synthetic sample files in `data/sample/`. No API keys, Kaggle logins, or third-party downloads are required at runtime.

## 1. Synthetic Dataset (Primary)
- **Source**: Generated deterministically by `src/valuation/synthetic.py` from a fixed random seed.
- **Location**: `data/sample/` (small committed synthetic CSV/JSON files for smoke/end-to-end runs).
- **Important Note**: All metrics produced on these files reflect **synthetic** data, not live market quotes.

## 2. Optional Real Government Curve (FRED US Treasury Constant Maturity)
- **Source**: Federal Reserve Economic Data (FRED), US Treasury Constant Maturity par yields (`DGS1MO`, `DGS3MO`, `DGS6MO`, `DGS1`, `DGS2`, `DGS3`, `DGS5`, `DGS7`, `DGS10`, `DGS20`, `DGS30`).
- **URL**: https://fred.stlouisfed.org/series/DGS10 (pattern for each series)
- **Access Date**: _Not downloaded yet (optional Phase 8)._
- **Licence Note**: US Treasury / Federal Reserve public data; check FRED series terms before redistributing. Do **not** commit FRED ICE BofA corporate spread indices (third-party licensed).
- **Preparation Command**: _To be documented if downloaded into `data/raw/`._

## 3. Optional Real Corporate Bond Trades (Kaggle Benchmark Bond Trade Price Challenge)
- **Source**: Kaggle "Benchmark Bond Trade Price Challenge" (US corporate bonds).
- **URL**: https://www.kaggle.com/c/benchmark-bond-trade-price-challenge/data
- **Access Date**: _Not downloaded yet (optional Phase 8)._
- **Licence Note**: Kaggle competition rules apply; manual download into `data/raw/` only. **Never committed** to git (`data/raw/` is git-ignored).
- **Preparation Command**: _To be documented if downloaded into `data/raw/`._

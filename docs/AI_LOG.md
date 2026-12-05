# AI Assistance Audit Log

This log records every AI tool used during development and every genuine mistake (flawed logic, wrong assumption, or bug) made by an AI assistant, how it was discovered, and how it was fixed. No fabricated entries are permitted.

## AI Tools Used
- **Claude**: Used for initial architecture planning and drafting the structured build prompt (`antigravity_prompt.md`).
- **Google Antigravity**: Used for code implementation, test authoring, Docker optimization, debugging, and verification.

## Recorded Mistakes & Fixes

### 1. Unnecessary `matplotlib` stack in core `requirements.lock` slowed cold Docker build past 3 minutes
- **What went wrong**: In Phase 1, I added `matplotlib` (which pulled in 7 transitive dependencies: `pillow`, `fonttools`, `kiwisolver`, `contourpy`, `pyparsing`, `cycler`, and `narwhals`) into the core `requirements.lock` for `make run`, even though Section 4 did not require `matplotlib` and calibration plots can be emitted as pure-Python SVG/HTML without extra dependencies.
- **How it was found**: During the Phase 1 clean build timing (`time make run`), the build took `4m10.370s` (>3 minute target). Inspecting the per-step Docker build log showed `pip install` took `171.8s`, of which the `matplotlib` stack accounted for ~25.7 MB (~36s download plus install/image export overhead).
- **How it was fixed**: Moved `matplotlib` and its 7 transitive dependencies from core `requirements.lock` and `pyproject.toml` core dependencies, moving optional visualization/UI packages (`streamlit`, `matplotlib`) into a separate pinned `requirements-ui.lock` used only by `make ui`.

### 2. Feature-level rating monotonicity missed end-to-end comparable-spread drops
- **What went wrong**: In Phase 4, I initially constrained LightGBM monotonicity only on `rating_ordinal` (`+1`), leaving `rating_is_unknown`, `comp_rating_spread_bps`, and `comp_rating_sector_spread_bps` unconstrained (`0`), and fell back `UNKNOWN` ratings to the overall market median (`comp_mkt`).
- **How it was found**: Testing end-to-end pipeline monotonicity by degrading `bond.rating` across `AAA -> AA -> ... -> B -> UNKNOWN` surfaced 41 violations (`B -> UNKNOWN` dropped because `UNKNOWN` fell back to `comp_mkt`, and one `AAA -> AA` pair dipped by `0.07 bps` via an unconstrained tree split on `comp_rating_spread_bps`).
- **How it was fixed**: In `features.py`, computed `comp_rating_spread_bps` and `comp_rating_sector_spread_bps` as point-in-time cumulative maxima over better-or-equal ratings (so `UNKNOWN` and noisy buckets inherit a conservative floor rather than an optimistic market median), and in `model.py`, constrained all rating-dependent spread features (`rating_ordinal`, `rating_is_unknown`, `comp_rating_spread_bps`, `comp_rating_sector_spread_bps`, `last_observed_spread_bps`, `rolling_mean_spread_90d_bps`) to `+1`.

### 3. Non-exchangeable AR(1) time-block split used in exchangeable conformal coverage test
- **What went wrong**: In Phase 5, I initially tested conformal empirical coverage by splitting consecutive chronological time blocks (`cal` then `test`) on `seed=31` where the latent market factor follows an AR(1) process (`0.94` persistence).
- **How it was found**: Running `pytest` failed `test_exchangeable_out_of_sample_empirical_coverage_within_tolerance` (`0.692` coverage vs `0.80 ± 0.087`). Diagnostics showed `market_factor_bps` drifted from `+4.52 bps` in `cal` to `-11.89 bps` in `test`, violating split conformal's exchangeability assumption.
- **How it was fixed**: Kept `train` and `scale` strictly chronological in the past, and randomly split the stationary post-scale non-stress observations 50/50 into `cal` and `test` for the exchangeable coverage invariant test (without loosening the binomial tolerance), while separately measuring chronological stress-shift failure and rolling recalibration recovery in `scripts/evaluate_conformal.py`.

### 4. Shrinking `demo` dataset to save seconds degraded `LightGBM` MAE before fixing schedule recomputation
- **What went wrong**: In Phase 6, to shave runtime from `demo`, I temporarily reduced the `demo` synthetic dataset from `80 bonds / 300 days` to `60 bonds / 220 days`, leaving too few training trades.
- **How it was found**: The `demo` summary output jumped from `LightGBM MAE = 32.30 bps` (`80/300`) to `87.23 bps` (`60/220`), while `demo` still took `31.61s` because `solve_historical_trade_spreads` recomputed identical bond cash-flow schedules repeatedly across trades.
- **How it was fixed**: Restored `80 bonds / 300 days` (`LightGBM MAE = 32.30 bps`) and added `@lru_cache` (`_generate_schedule_cached`) in `src/valuation/cashflows.py`, cutting `demo` execution to `16.89s` and the full 41-test suite from `74.96s` down to `34.17s`.

### 5. `NameError` in `subgroup_breakdown` and parallel `uv` bandwidth contention
- **What went wrong**: (a) In Phase 7, `subgroup_breakdown` in `src/valuation/evaluate.py` referenced `y_true_dirty_price` instead of its parameter `y_true_price`. (b) Testing `uv:0.6.14` for parallel wheel downloads in `Dockerfile` took `186.8s` (+ `12.7s` image pull) on this ~`0.8 MB/s` Wi-Fi link because 8 concurrent downloads saturated the single link and stalled small wheels for ~90s.
- **How it was found**: (a) Caught immediately by `tests/unit/test_evaluate.py::test_evaluate_subgroups_and_svg_plot`. (b) Measured in Docker build logs (`task-396` vs `task-411`).
- **How it was fixed**: Fixed the variable name to `y_true_price[idx]` in `src/valuation/evaluate.py` (all 42 tests pass), and reverted `Dockerfile` to single-stream `pip install --no-compile` (`69.2s`) while keeping third-party `site-packages/*/tests` stripping (`export` cut from `23.7s` to `14.5s`).

### 6. `ldconfig` did not register `libgomp.so.1` symlink due to `auditwheel`-mangled `SONAME`
- **What went wrong**: When removing `apt-get` and symlinking `scikit-learn`'s bundled `libgomp-e985bcbb.so.1.0.0` to `/usr/local/lib/libgomp.so.1`, I relied on `ldconfig` alone without setting `LD_LIBRARY_PATH`.
- **How it was found**: Running `make run` failed immediately on `import lightgbm` with `OSError: libgomp.so.1: cannot open shared object file` (`task-437`). Inspection showed `auditwheel` mangled the wheel's internal `SONAME` to `libgomp-e985bcbb.so.1`, so `ldconfig` did not cache the `libgomp.so.1` symlink.
- **How it was fixed**: Added `ENV LD_LIBRARY_PATH=/usr/local/lib` in `Dockerfile`, enabling `dlopen("libgomp.so.1")` to resolve the hash-pinned `scikit-learn` shared library directly (`42 passed`, LightGBM train/predict verified).

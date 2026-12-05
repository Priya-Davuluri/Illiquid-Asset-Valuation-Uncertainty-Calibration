Submission Header: Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration
Candidate Name: Davuluri Maruthi Priya
Institution & Registration number: [Vellore Institute Of Technology, Andhra Pradesh | 23BCE20028]
GitHub Repository Link: https://github.com/Priya-Davuluri/Illiquid-Asset-Valuation-Uncertainty-Calibration
Target Commit Hash: 2c2b1b666118335e36fa345b92af9980abf78d84

## 1. Problem Definition
Illiquid fixed-income bonds trade sparsely, leaving stale or absent market quotes. A valuation engine must infer point-in-time credit spreads over a government zero curve without future leakage and accompany clean/dirty prices with mathematically calibrated 80%, 90%, and 95% prediction intervals that widen under staleness and flag regime shifts.

## 2. Solution Approach with usecase
Users run one offline command (`make run`) or CLI subcommands (`generate`, `train`, `predict`, `evaluate`, `demo`). Step-by-step: (1) `adapters.py` maps arbitrary CSV/JSON schemas via `ColumnMapping`, routing malformed/matured rows to `rejects.json`; (2) `curve.py` fits Nelson-Siegel zero curves; (3) `features.py` solves historical spreads from pre-valuation trades (`trade_date < valuation_date`); (4) `model.py` trains rating-monotonic LightGBM alongside Rating-Tenor Median and Ridge baselines; (5) `uncertainty.py` outputs calibrated spread/price intervals, grades (`A`–`D`), and warnings.
**Trade-off**: Predicting spread over the curve instead of raw price preserves exact cash-flow sensitivity and pull-to-par, at the cost of requiring valid term sheets and curve points.

## 3. User Interface Design
CLI (`python -m valuation.cli`) provides `generate`, `train`, `predict --input FILE --output FILE`, `evaluate`, and `demo`, with `--mapping-file`, clean empty-file handling, and `rejects.json`. Optional Streamlit UI (`make ui`, `http://localhost:8501`, isolated via `Dockerfile.ui`) supports single-bond forms and CSV uploads with downloads without slowing `make run`.

## 4. System Architecture & Technical Approach
Bond schedules support `30/360 US`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT ICMA`, stubs, EOM, and zero coupons, discounting via $P_{\text{dirty}}(s) = \sum_i CF_i (1 + (z(t_i)+s)/f)^{-ft_i}$ and inverting via Brent's method (`brentq`). Callable bonds price to worst (`CALLABLE_PRICED_TO_WORST`) or reject if call terms lack.
History splits chronologically (`50%` train, `15%` scale-fit, `15%` calibration, `20%` test). `MonotonicLightGBMModel` (Huber loss, `+1` monotonicity on `rating_ordinal`, `rating_is_unknown`, and cumulative-max comparable spreads) runs over binary-searched (`bisect_left`) point-in-time features.
Normalized split conformal scores $a_i = |y_i - \hat{y}_i|/\sigma(x_i)$ use $\sigma(x) = \sigma_{\text{base}}(x_{\text{no\_stale}}) \cdot m_{\text{iso}}(\text{staleness})$ fitted on the `scale` split, with finite-sample quantiles at rank $\lceil (n+1)(1-\alpha) \rceil$ and liquidity-bucket fallback.

## 5. Invariants, Concurrency & Edge Conditions
**Concurrency**: Single-process, single-threaded (`n_jobs=1`, `deterministic=True`) batch execution with `@lru_cache` schedule memoization—zero shared mutable state or race conditions.
**Invariants**: 42 pytest/Hypothesis tests enforce yield-price monotonicity, clean/dirty identity, zero future leakage, end-to-end rating monotonicity, interval nesting ($80\% \subseteq 90\% \subseteq 95\%$), non-narrowing staleness, determinism, and exchangeable OOS coverage.
**Edge Cases**: Empty/1-row files, duplicate IDs, `NaN`/`Inf`, leap days, EOM, negative rates, matured/callable-incomplete bonds, unknown ratings, unseen sectors, cold start, and insufficient calibration data ($n < 19$ for 95%).

## 6. Empirical Benchmarks & Performance Metrics
All metrics use **100% synthetic data** (`seed=42`, 200 bonds, 504 business days, 60-day stress regime; `Python 3.12.16`, WSL2 Linux x86_64, 8 vCPUs):
- **Models (`n=506` test trades)**: LightGBM MAE/RMSE `33.96/50.82 bps` (fit `1.035s`) beats Rating-Tenor Median (`45.12/62.96 bps`) and Ridge (`74.22/90.02 bps`), plus `43.09 bps` MAE on illiquid (`n=40`) and `46.79 bps` on stress (`n=301`).
- **Static vs. Adaptive Conformal (`seed=42`)**: Static hits `82.4%/91.2%/93.7%` in Normal (`n=205`, 95% width `80.3 bps`) but collapses to `36.9%/48.5%/55.5%` in Stress (`n=301`). Point-in-time rolling adaptive (`window=60`, tuned on separate seeds `101, 102`) recovers Stress 95% coverage to `92.4%` with wider `257.44 bps` intervals (`88.4%` shift flags). Over 5 unseen seeds (`42, 7, 19, 55, 88`, `n=2229`), Adaptive lifts Stress 95% coverage from `48.0% -> 93.1%` (width `125.0 -> 432.4 bps`), Illiquid (`n=154`) `74.0% -> 90.9%`, Cold-Start (`n=71`) `81.7% -> 91.5%`.
- **Weakest Slices & False Flags**: `B`-rated adaptive 95% coverage reaches `81.5%` (`n=92`, MAE `66.59 bps`) vs. `94.7%–100%` for `BB`–`AAA`; `MARKET_SHIFT_DETECTED` triggers on `20.9%` of 5-seed normal cases vs. `4.6%` in tuning.
- **Latency, Throughput & Clean Build**: Single-bond latency (`n=100`): `p50=6.552 ms`, `p95=10.753 ms`, `p99=27.182 ms`. Throughput: `1x` (100 bonds) `0.7581s` (`131.91/s`), `10x` (1000 bonds) `3.5116s` (`284.77/s`). Clean `make run` (base pull + build + `--network none` demo): `2m16s` (`2m15.993s`) and `2m42s` (`2m41.853s`) on fresh clone.

## 7. Trade-Off Analysis & Scalability Limits
Using LightGBM over deep models trades representation power for `~1s` training, monotonicity constraints, and CPU predictability. Keeping `pip` single-stream + symlinking `scikit-learn`'s hash-pinned `libgomp` cut clean builds to `136.0s` (vs. `uv`'s `186.8s` multi-stream saturation on `0.8 MB/s` Wi-Fi).
**10x Bottleneck**: `solve_historical_trade_spreads` runs scalar `brentq` sequentially per trade. Fix: vectorize Newton-Raphson warm-started from prior bond spread with `brentq` fallback, and persist solved historical spreads incrementally.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools**: Claude (planning/build prompt) and Google Antigravity (implementation, testing, Docker optimization).
- **Real Bugs Logged in `docs/AI_LOG.md`**: (1) Feature-level `rating_ordinal` monotonicity left `comp_rating_spread_bps` unconstrained and fell back `UNKNOWN` to `comp_mkt`, causing 41 end-to-end monotonicity drops—fixed via cumulative-max comparable features and multi-column `+1` constraints; (2) `ldconfig` skipped the `libgomp.so.1` symlink due to `auditwheel`-mangled `SONAME`, fixed with `ENV LD_LIBRARY_PATH=/usr/local/lib`.

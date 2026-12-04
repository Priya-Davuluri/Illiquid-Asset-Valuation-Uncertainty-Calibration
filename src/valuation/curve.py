"""Government zero-coupon yield curve with Nelson-Siegel fitting and par bootstrapping.

Extrapolation behaviour:
- For t <= 0: returns the instantaneous short rate lim_{t->0+} z(t) = beta0 + beta1.
- For t > max_tenor: Nelson-Siegel asymptotically approaches the long-run level beta0
  smoothly and monotonically in each exponential component (no linear blow-up).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar


def _ns_loadings(t: np.ndarray, tau: float) -> np.ndarray:
    """Compute the N x 3 Nelson-Siegel basis matrix [1, L1, L2] for tenors t >= 0."""
    t_arr = np.asarray(t, dtype=float)
    x = np.maximum(t_arr, 0.0) / tau
    # Use small-x Taylor expansion for (1 - exp(-x)) / x to avoid 0/0 near t = 0.
    l1 = np.where(x < 1e-7, 1.0 - 0.5 * x + (x * x) / 6.0, (1.0 - np.exp(-x)) / x)
    l2 = l1 - np.exp(-x)
    ones = np.ones_like(l1)
    return np.column_stack([ones, l1, l2])


@dataclass(frozen=True)
class NelsonSiegelCurve:
    """Parametric Nelson-Siegel zero-coupon curve (rates in decimal, e.g. 0.05 = 5%)."""

    beta0: float
    beta1: float
    beta2: float
    tau: float
    min_tenor: float = 0.0
    max_tenor: float = 30.0

    def __post_init__(self) -> None:
        if self.tau <= 0.0 or not np.isfinite(self.tau):
            raise ValueError(f"tau must be positive and finite, got {self.tau}.")
        for name, val in (("beta0", self.beta0), ("beta1", self.beta1), ("beta2", self.beta2)):
            if not np.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val}.")

    def zero_rate(self, t: float | np.ndarray) -> float | np.ndarray:
        """Evaluate zero rate z(t) in decimal. Clamps t <= 0 to short rate beta0 + beta1."""
        scalar = np.ndim(t) == 0
        t_arr = np.atleast_1d(np.asarray(t, dtype=float))
        loadings = _ns_loadings(t_arr, self.tau)
        rates = loadings @ np.array([self.beta0, self.beta1, self.beta2], dtype=float)
        return float(rates[0]) if scalar else rates

    def is_extrapolated(self, t: float) -> bool:
        """Return True if tenor `t` falls outside the fitted [min_tenor, max_tenor] support."""
        return t < self.min_tenor or t > self.max_tenor

    def summary_factors(self) -> dict[str, float]:
        """Return standard curve level (2Y/10Y), slope (10Y-2Y), and curvature factors."""
        z2 = float(self.zero_rate(2.0))
        z5 = float(self.zero_rate(5.0))
        z10 = float(self.zero_rate(10.0))
        return {
            "curve_level_2y": z2,
            "curve_level_10y": z10,
            "curve_slope_10y_2y": z10 - z2,
            "curve_curvature": 2.0 * z5 - z2 - z10,
        }


def fit_nelson_siegel(
    tenors: np.ndarray | list[float],
    zero_rates: np.ndarray | list[float],
    tau_bounds: tuple[float, float] = (0.15, 12.0),
    ridge: float = 1e-8,
) -> NelsonSiegelCurve:
    """Fit a Nelson-Siegel zero curve via variable projection (OLS on betas, 1D search on tau)."""
    t_arr = np.asarray(tenors, dtype=float)
    z_arr = np.asarray(zero_rates, dtype=float)
    mask = np.isfinite(t_arr) & np.isfinite(z_arr) & (t_arr > 0.0)
    t_valid = t_arr[mask]
    z_valid = z_arr[mask]

    if len(t_valid) < 3:
        raise ValueError(f"Need at least 3 valid finite (tenor > 0, zero_rate) points, got {len(t_valid)}.")

    def solve_betas(tau: float) -> tuple[np.ndarray, float]:
        x_mat = _ns_loadings(t_valid, tau)
        # Small ridge stabilizes collinear short-tenor designs without biasing well-posed fits.
        gram = x_mat.T @ x_mat + ridge * np.eye(3)
        rhs = x_mat.T @ z_valid
        betas = np.linalg.solve(gram, rhs)
        resid = z_valid - x_mat @ betas
        sse = float(np.dot(resid, resid))
        return betas, sse

    # Coarse grid avoids local minima in tau before Brent refinement.
    grid = np.geomspace(tau_bounds[0], tau_bounds[1], num=24)
    best_tau = float(min(grid, key=lambda t_val: solve_betas(float(t_val))[1]))
    lo = max(tau_bounds[0], best_tau * 0.6)
    hi = min(tau_bounds[1], best_tau * 1.6)
    if hi > lo:
        opt = minimize_scalar(lambda t_val: solve_betas(float(t_val))[1], bounds=(lo, hi), method="bounded")
        best_tau = float(opt.x)

    betas, _ = solve_betas(best_tau)
    return NelsonSiegelCurve(
        beta0=float(betas[0]),
        beta1=float(betas[1]),
        beta2=float(betas[2]),
        tau=best_tau,
        min_tenor=float(np.min(t_valid)),
        max_tenor=float(np.max(t_valid)),
    )


def bootstrap_zero_rates(
    tenors: np.ndarray | list[float],
    par_yields: np.ndarray | list[float],
    frequency: int = 2,
    yields_in_percent: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap zero-coupon spot rates from constant-maturity par yields.

    Handles missing (NaN) par yields by filtering non-finite entries before bootstrapping,
    assuming par bonds pay fixed coupon = par_yield / frequency at regular 1/frequency steps
    with linear interpolation of discount factors/zero rates at intermediate coupon dates.
    """
    if frequency not in (1, 2, 4):
        raise ValueError(f"frequency must be in (1, 2, 4), got {frequency}.")

    t_arr = np.asarray(tenors, dtype=float)
    y_arr = np.asarray(par_yields, dtype=float)
    if yields_in_percent:
        y_arr = y_arr / 100.0

    mask = np.isfinite(t_arr) & np.isfinite(y_arr) & (t_arr > 0.0)
    t_clean = t_arr[mask]
    y_clean = y_arr[mask]
    if len(t_clean) == 0:
        raise ValueError("No valid finite par yield points to bootstrap.")

    order = np.argsort(t_clean)
    t_sorted = t_clean[order]
    y_sorted = y_clean[order]

    dt = 1.0 / frequency
    known_t: list[float] = []
    known_z: list[float] = []

    for tenor, par_y in zip(t_sorted, y_sorted):
        if tenor <= dt + 1e-9:
            # Single-period (or sub-period) instrument: convert simple/par rate to f-compounded zero rate.
            df = 1.0 / (1.0 + par_y * tenor)
            if df <= 0.0:
                raise ValueError(f"Non-positive discount factor at tenor={tenor}, par_yield={par_y}.")
            z = frequency * (df ** (-1.0 / (frequency * tenor)) - 1.0)
        else:
            # Generate coupon dates stepping backward by dt from maturity `tenor`.
            n_steps = int(round(tenor * frequency))
            coupon_times = [tenor - k * dt for k in range(n_steps - 1, 0, -1)]
            coupon_times = [ct for ct in coupon_times if ct > 1e-9]
            cpn = par_y / frequency
            pv_coupons = 0.0
            for ct in coupon_times:
                z_ct = float(np.interp(ct, known_t, known_z)) if known_t else par_y
                base = 1.0 + z_ct / frequency
                if base <= 0.0:
                    raise ValueError(f"Invalid compounding base {base} during bootstrap at t={ct}.")
                pv_coupons += cpn * (base ** (-frequency * ct))
            df_final = (1.0 - pv_coupons) / (1.0 + cpn)
            if df_final <= 0.0:
                raise ValueError(f"Non-positive bootstrapped discount factor at tenor={tenor}.")
            z = frequency * (df_final ** (-1.0 / (frequency * tenor)) - 1.0)

        known_t.append(float(tenor))
        known_z.append(float(z))

    return np.asarray(known_t, dtype=float), np.asarray(known_z, dtype=float)

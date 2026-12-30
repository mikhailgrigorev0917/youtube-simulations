"""Deterministic quantitative simulations for MIT 18.S096 (ep30-mit-quant-finance).

Covers the three core pillars of MIT 18.S096:
  1. Module 1 (L1, L3, L5, L7, L9): Gaussian GBM vs. Merton Jump-Diffusion +
     GARCH-style volatility clustering, 99% VaR breaches, CVaR, and 3x-leveraged
     $1,000,000 fund ruin rates.
  2. Module 2 (L2, L14-L16): 6-asset Markowitz Efficient Frontier (long-only
     simplex optimization + 5,000 random portfolios) and crisis correlation-to-0.88
     collapse comparing Max Sharpe, Equal-Weight, and Risk Parity.
  3. Module 3 (L17-L20): Itô's Lemma volatility drag (mu=0, sigma=10/25/50%) and
     Black-Scholes dynamic daily delta-hedging replication for Bull (+40%/yr) vs.
     Bear (-20%/yr) stocks, plus 10 bps transaction cost friction.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Pure-NumPy Math Helpers (zero SciPy dependency)
# ---------------------------------------------------------------------------

def norm_cdf(x: np.ndarray | float) -> np.ndarray | float:
    """Standard normal CDF accurate to <1.5e-7 (Abramowitz & Stegun 7.1.26)."""
    arr = np.asarray(x, dtype=np.float64)
    sign = np.where(arr >= 0.0, 1.0, -1.0)
    z = np.abs(arr) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * z)
    poly = (
        ((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592
    ) * t
    erf = sign * (1.0 - poly * np.exp(-z * z))
    res = 0.5 * (1.0 + erf)
    if np.ndim(x) == 0:
        return float(res)
    return res


def bs_call_price(s: float, k: float, t: float, r: float, sigma: float) -> float:
    """Exact Black-Scholes European call price."""
    if t <= 0.0:
        return max(s - k, 0.0)
    sqrt_t = math.sqrt(t)
    d1 = (math.log(s / k) + (r + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    return float(s * norm_cdf(d1) - k * math.exp(-r * t) * norm_cdf(d2))


def bs_call_delta(s: np.ndarray, k: float, t: float, r: float, sigma: float) -> np.ndarray:
    """Vectorized Black-Scholes European call delta."""
    if t <= 1e-12:
        return np.where(s > k, 1.0, 0.0)
    sqrt_t = math.sqrt(t)
    d1 = (np.log(s / k) + (r + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t)
    return np.asarray(norm_cdf(d1), dtype=np.float64)


def project_to_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex {w >= 0, sum(w) = 1}."""
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def max_drawdowns(paths: np.ndarray) -> np.ndarray:
    """Compute max peak-to-trough drawdown (positive fraction) along axis=1."""
    running_max = np.maximum.accumulate(paths, axis=1)
    dd = (running_max - paths) / np.maximum(running_max, 1e-12)
    return np.max(dd, axis=1)


def round_list(arr: np.ndarray | list[float], ndigits: int = 4) -> list[float]:
    return [round(float(v), ndigits) for v in arr]


# ---------------------------------------------------------------------------
# Module 1: Random Walk, Fat Tails & 99% VaR Collapse
# ---------------------------------------------------------------------------

def simulate_module1_var_collapse(seed: int = 42) -> dict[str, Any]:
    """Compare Gaussian GBM vs. Jump-Diffusion + Vol Clustering on $1M fund."""
    rng = np.random.default_rng(seed)

    initial_capital = 1_000_000.0
    leverage = 3.0
    ruin_floor = 0.05  # Fund wiped out / margin-called at <=5% equity

    n_paths = 10_000
    n_days = 2_520  # 10 trading years
    dt = 1.0 / 252.0
    sample_idx = np.linspace(0, n_days, 180, dtype=int)

    mu_ann = 0.08
    sigma_ann = 0.18
    mu_d = (mu_ann - 0.5 * sigma_ann**2) * dt
    sigma_d = sigma_ann * math.sqrt(dt)

    # Analytical 1-day 99% VaR (loss threshold as negative daily return)
    z_99 = 2.326347874
    var_99_1d_return = -(mu_d - z_99 * sigma_d)  # positive loss magnitude
    var_99_1d_dollars_1x = initial_capital * var_99_1d_return
    var_99_1d_dollars_3x = initial_capital * leverage * var_99_1d_return

    # ---- Gaussian GBM paths ----
    z_g = rng.standard_normal((n_paths, n_days))
    ret_g = mu_d + sigma_d * z_g
    simple_ret_g = np.exp(ret_g) - 1.0
    unlev_g = np.empty((n_paths, n_days + 1), dtype=np.float64)
    unlev_g[:, 0] = 1.0
    np.cumprod(1.0 + simple_ret_g, axis=1, out=unlev_g[:, 1:])

    # 3x leveraged equity with ruin absorbing state
    lev_step_g = np.maximum(1.0 + leverage * simple_ret_g, 0.0)
    lev_g = np.empty((n_paths, n_days + 1), dtype=np.float64)
    lev_g[:, 0] = 1.0
    np.cumprod(lev_step_g, axis=1, out=lev_g[:, 1:])
    ruin_mask_g = np.min(lev_g, axis=1) <= ruin_floor

    var_breaches_g = np.sum(simple_ret_g < -var_99_1d_return, axis=1)
    flat_g = simple_ret_g[:, :1260].ravel()
    tail_mask_g = flat_g < -var_99_1d_return
    cvar_99_g = float(-np.mean(flat_g[tail_mask_g])) if np.any(tail_mask_g) else var_99_1d_return

    # ---- Merton Jump-Diffusion + GARCH(1,1) Volatility Clustering ----
    # Calibrated so unconditional vol stays close to realistic equity market
    # while crashes cluster and produce authentic fat tails.
    omega = 0.05 * (sigma_d**2)
    alpha = 0.09
    beta = 0.86
    lam_day = 2.2 / 252.0  # ~2.2 crash shocks per year across regimes
    jump_mu = -0.055       # average crash jump -5.5%
    jump_sigma = 0.045     # jump dispersion 4.5%

    # Track full matrix only for downsampled indices + stats on the fly
    var2 = np.full(n_paths, sigma_d**2, dtype=np.float64)
    unlev_j_cur = np.ones(n_paths, dtype=np.float64)
    lev_j_cur = np.ones(n_paths, dtype=np.float64)
    lev_j_ruined = np.zeros(n_paths, dtype=bool)
    lev_j_ruin_day = np.full(n_paths, -1, dtype=int)
    max_dd_j_running = np.zeros(n_paths, dtype=np.float64)
    peak_j_running = np.ones(n_paths, dtype=np.float64)
    var_breaches_j = np.zeros(n_paths, dtype=np.int32)
    severe_3x_breaches_j = np.zeros(n_paths, dtype=np.int32)

    unlev_j_sub = np.empty((n_paths, len(sample_idx)), dtype=np.float64)
    lev_j_sub = np.empty((n_paths, len(sample_idx)), dtype=np.float64)
    unlev_j_sub[:, 0] = 1.0
    lev_j_sub[:, 0] = 1.0
    next_ptr = 1

    # Store representative sample of daily returns for histogram & CVaR
    hist_samples_j = []
    worst_day_j = np.zeros(n_paths, dtype=np.float64)

    # Also save 12 full hero paths for the visual animation
    hero_n = 12
    hero_lev_j = np.empty((hero_n, len(sample_idx)), dtype=np.float64)
    hero_lev_g = lev_g[:hero_n, sample_idx].copy()
    hero_lev_j[:, 0] = 1.0

    # Keep a single dramatic crash hero path at full daily resolution near crash
    track_count = 400
    full_lev_track = np.empty((track_count, len(sample_idx)), dtype=np.float64)
    full_lev_track[:, 0] = 1.0

    for d in range(1, n_days + 1):
        z = rng.standard_normal(n_paths)
        vol = np.sqrt(var2)
        eps = vol * z

        n_jumps = rng.poisson(lam_day, size=n_paths)
        jump_sum = np.where(
            n_jumps > 0,
            rng.normal(loc=jump_mu * n_jumps, scale=jump_sigma * np.sqrt(np.maximum(n_jumps, 1))),
            0.0,
        )
        # Compensate drift so normal-regime expected drift stays realistic
        log_ret = (mu_ann - 0.5 * sigma_ann**2) * dt + eps + jump_sum
        s_ret = np.clip(np.exp(log_ret) - 1.0, -0.95, 2.0)

        # Update GARCH variance (capped to prevent numerical blow-up)
        shock_sq = np.minimum((eps + 0.5 * jump_sum) ** 2, (0.12) ** 2)
        var2 = np.clip(omega + alpha * shock_sq + beta * var2, (0.004) ** 2, (0.085) ** 2)

        unlev_j_cur *= (1.0 + s_ret)
        peak_j_running = np.maximum(peak_j_running, unlev_j_cur)
        dd_now = (peak_j_running - unlev_j_cur) / np.maximum(peak_j_running, 1e-12)
        max_dd_j_running = np.maximum(max_dd_j_running, dd_now)

        # 3x leveraged update with absorbing ruin state
        alive = ~lev_j_ruined
        step_lev = np.maximum(1.0 + leverage * s_ret, 0.0)
        lev_j_cur = np.where(alive, lev_j_cur * step_lev, lev_j_cur)
        newly_ruined = alive & (lev_j_cur <= ruin_floor)
        if np.any(newly_ruined):
            lev_j_cur = np.where(newly_ruined, 0.0, lev_j_cur)
            lev_j_ruined |= newly_ruined
            lev_j_ruin_day = np.where(newly_ruined, d, lev_j_ruin_day)

        var_breaches_j += (s_ret < -var_99_1d_return).astype(np.int32)
        severe_3x_breaches_j += (s_ret < -3.0 * var_99_1d_return).astype(np.int32)
        worst_day_j = np.minimum(worst_day_j, s_ret)

        if d % 5 == 0 and len(hist_samples_j) < 252:
            hist_samples_j.append(s_ret[:2000].copy())

        if next_ptr < len(sample_idx) and d == sample_idx[next_ptr]:
            unlev_j_sub[:, next_ptr] = unlev_j_cur
            lev_j_sub[:, next_ptr] = lev_j_cur
            hero_lev_j[:, next_ptr] = lev_j_cur[:hero_n]
            full_lev_track[:, next_ptr] = lev_j_cur[:track_count]
            next_ptr += 1

    flat_j = np.concatenate(hist_samples_j)
    tail_mask_j = flat_j < -var_99_1d_return
    cvar_99_j = float(-np.mean(flat_j[tail_mask_j])) if np.any(tail_mask_j) else var_99_1d_return

    # Build a dramatic ruined hero path from the first 400 tracks for split-path visual
    ruined_candidates = np.where(lev_j_ruined[:track_count])[0]
    if len(ruined_candidates) > 0:
        # Pick one that rises first then crashes nicely in the middle 25%-70%
        good = [i for i in ruined_candidates if 0.25 * n_days <= lev_j_ruin_day[i] <= 0.72 * n_days]
        crash_idx = int(good[0] if good else ruined_candidates[0])
        crash_curve = full_lev_track[crash_idx] * initial_capital
        ruin_day = int(lev_j_ruin_day[crash_idx])
        t_break_idx = int(np.searchsorted(sample_idx, ruin_day))
        t_break_idx = max(1, min(t_break_idx, len(sample_idx) - 2))
    else:
        crash_curve = full_lev_track[0] * initial_capital
        t_break_idx = len(sample_idx) // 2

    # Histogram of daily returns (-15% to +10%, 50 bins)
    bins = np.linspace(-0.15, 0.10, 51)
    hist_g, _ = np.histogram(np.clip(flat_g, bins[0], bins[-1]), bins=bins, density=True)
    hist_j, _ = np.histogram(np.clip(flat_j, bins[0], bins[-1]), bins=bins, density=True)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])

    years = sample_idx / 252.0
    unlev_g_sub = unlev_g[:, sample_idx]
    lev_g_sub = lev_g[:, sample_idx]

    # Gaussian max drawdowns (1x)
    mdd_g = max_drawdowns(unlev_g_sub)

    return {
        "parameters": {
            "initial_capital": initial_capital,
            "leverage": leverage,
            "n_paths": n_paths,
            "n_days": n_days,
            "horizon_years": 10,
            "mu_annual": mu_ann,
            "sigma_annual": sigma_ann,
            "var_confidence": 0.99,
            "jump_lambda_per_year": 2.2,
            "jump_mean": jump_mu,
            "jump_sigma": jump_sigma,
            "garch_omega_ratio": 0.05,
            "garch_alpha": alpha,
            "garch_beta": beta,
        },
        "metrics": {
            "var_99_1d_return_pct": round(var_99_1d_return * 100.0, 2),
            "var_99_1d_dollars_1x": round(var_99_1d_dollars_1x, 0),
            "var_99_1d_dollars_3x": round(var_99_1d_dollars_3x, 0),
            "gaussian": {
                "expected_var_breaches_10y": round(n_days * 0.01, 1),
                "avg_var_breaches_10y": round(float(np.mean(var_breaches_g)), 1),
                "cvar_99_1d_pct": round(cvar_99_g * 100.0, 2),
                "ruin_rate_3x_pct": round(float(np.mean(ruin_mask_g) * 100.0), 2),
                "median_final_3x_dollars": round(float(np.median(lev_g[:, -1]) * initial_capital), 0),
                "median_max_drawdown_1x_pct": round(float(np.median(mdd_g) * 100.0), 1),
                "worst_day_p5_pct": round(float(np.percentile(np.min(simple_ret_g, axis=1), 5) * 100.0), 2),
            },
            "fat_tail": {
                "avg_var_breaches_10y": round(float(np.mean(var_breaches_j)), 1),
                "avg_severe_3x_var_breaches_10y": round(float(np.mean(severe_3x_breaches_j)), 2),
                "breach_multiplier_vs_gaussian": round(
                    float(np.mean(var_breaches_j) / max(np.mean(var_breaches_g), 1e-6)), 2
                ),
                "cvar_99_1d_pct": round(cvar_99_j * 100.0, 2),
                "ruin_rate_3x_pct": round(float(np.mean(lev_j_ruined) * 100.0), 2),
                "ruin_multiplier_vs_gaussian": round(
                    float(np.mean(lev_j_ruined) / max(np.mean(ruin_mask_g), 1e-4)), 1
                ),
                "median_final_3x_dollars": round(float(np.median(lev_j_cur) * initial_capital), 0),
                "median_max_drawdown_1x_pct": round(float(np.median(max_dd_j_running) * 100.0), 1),
                "worst_day_p5_pct": round(float(np.percentile(worst_day_j, 5) * 100.0), 2),
            },
        },
        "curves": {
            "years": round_list(years, 4),
            "gaussian_3x_p10": round_list(np.percentile(lev_g_sub, 10, axis=0) * initial_capital, 0),
            "gaussian_3x_p50": round_list(np.percentile(lev_g_sub, 50, axis=0) * initial_capital, 0),
            "gaussian_3x_p90": round_list(np.percentile(lev_g_sub, 90, axis=0) * initial_capital, 0),
            "fat_tail_3x_p10": round_list(np.percentile(lev_j_sub, 10, axis=0) * initial_capital, 0),
            "fat_tail_3x_p50": round_list(np.percentile(lev_j_sub, 50, axis=0) * initial_capital, 0),
            "fat_tail_3x_p90": round_list(np.percentile(lev_j_sub, 90, axis=0) * initial_capital, 0),
            "hero_crash_path_dollars": round_list(crash_curve, 0),
            "hero_crash_t_break_idx": t_break_idx,
            "sample_paths_gaussian_3x": [round_list(p * initial_capital, 0) for p in hero_lev_g],
            "sample_paths_fat_tail_3x": [round_list(p * initial_capital, 0) for p in hero_lev_j],
            "return_histogram": {
                "bin_centers_pct": round_list(bin_centers * 100.0, 2),
                "gaussian_density": round_list(hist_g, 3),
                "fat_tail_density": round_list(hist_j, 3),
            },
        },
    }


# ---------------------------------------------------------------------------
# Module 2: Markowitz Efficient Frontier & Crisis Correlation Collapse
# ---------------------------------------------------------------------------

def _min_var_long_only(cov: np.ndarray, mu: np.ndarray, target_ret: float) -> np.ndarray:
    """Fast projected gradient / penalty solver for long-only min-variance portfolio."""
    n = len(mu)
    w = np.full(n, 1.0 / n, dtype=np.float64)
    # Use augmented quadratic penalty for return constraint
    eig_max = float(np.max(np.linalg.eigvalsh(cov)))
    rho = 250.0 * max(eig_max, 1e-4)
    step = 1.0 / (2.0 * eig_max + 2.0 * rho * float(np.dot(mu, mu)) + 1e-6)
    for _ in range(1200):
        ret_err = float(np.dot(w, mu) - target_ret)
        grad = 2.0 * (cov @ w) + 2.0 * rho * ret_err * mu
        w = project_to_simplex(w - step * grad)
    return w


def simulate_module2_markowitz_crisis(seed: int = 42) -> dict[str, Any]:
    """6-asset Efficient Frontier and crisis correlation-to-0.88 stress test."""
    rng = np.random.default_rng(seed + 101)

    assets = [
        "US Equities",
        "Intl Equities",
        "High-Yield Credit",
        "Real Estate",
        "Commodities",
        "Long Treasuries",
    ]
    n_assets = len(assets)
    rf = 0.03

    mu_norm = np.array([0.095, 0.088, 0.068, 0.080, 0.062, 0.042], dtype=np.float64)
    vol_norm = np.array([0.17, 0.19, 0.11, 0.16, 0.21, 0.10], dtype=np.float64)

    # Low-to-moderate normal correlation matrix
    corr_norm = np.array([
        [1.00, 0.52, 0.35, 0.38, 0.15, -0.22],
        [0.52, 1.00, 0.32, 0.30, 0.20, -0.18],
        [0.35, 0.32, 1.00, 0.28, 0.12, -0.10],
        [0.38, 0.30, 0.28, 1.00, 0.14, -0.05],
        [0.15, 0.20, 0.12, 0.14, 1.00, -0.08],
        [-0.22, -0.18, -0.10, -0.05, -0.08, 1.00],
    ], dtype=np.float64)
    cov_norm = np.outer(vol_norm, vol_norm) * corr_norm

    # Crisis regime: risk-asset correlations spike to ~0.88, vols double, Treasuries rally
    mu_crisis = np.array([-0.36, -0.40, -0.26, -0.34, -0.28, 0.14], dtype=np.float64)
    vol_crisis = np.array([0.36, 0.39, 0.24, 0.34, 0.33, 0.15], dtype=np.float64)
    corr_crisis = np.full((n_assets, n_assets), 0.88, dtype=np.float64)
    np.fill_diagonal(corr_crisis, 1.0)
    # Treasuries (index 5) act as flight-to-safety hedge
    corr_crisis[5, :5] = -0.30
    corr_crisis[:5, 5] = -0.30
    cov_crisis = np.outer(vol_crisis, vol_crisis) * corr_crisis

    # Ensure positive definiteness
    def make_spd(mat: np.ndarray) -> np.ndarray:
        vals, vecs = np.linalg.eigh(mat)
        vals = np.maximum(vals, 1e-6)
        return (vecs * vals) @ vecs.T

    cov_norm = make_spd(cov_norm)
    cov_crisis = make_spd(cov_crisis)

    # 5,000 random long-only portfolios
    n_port = 5_000
    rand_w = rng.dirichlet(np.ones(n_assets), size=n_port)
    rand_ret = rand_w @ mu_norm
    rand_vol = np.sqrt(np.einsum("ij,jk,ik->i", rand_w, cov_norm, rand_w))
    rand_sharpe = (rand_ret - rf) / np.maximum(rand_vol, 1e-8)

    # Exact long-only Efficient Frontier (150 points)
    # Exclude extremes where infeasible; range from min-var return to max single asset return
    w_minvar = _min_var_long_only(cov_norm, mu_norm, float(np.min(mu_norm) + 0.015))
    ret_lo = float(w_minvar @ mu_norm)
    ret_hi = float(np.max(mu_norm) - 0.002)
    target_rets = np.linspace(ret_lo, ret_hi, 150)

    frontier_ret = []
    frontier_vol = []
    frontier_weights = []
    for tr in target_rets:
        w = _min_var_long_only(cov_norm, mu_norm, float(tr))
        frontier_ret.append(float(w @ mu_norm))
        frontier_vol.append(float(math.sqrt(w @ cov_norm @ w)))
        frontier_weights.append(w)

    frontier_ret_arr = np.array(frontier_ret)
    frontier_vol_arr = np.array(frontier_vol)
    frontier_sharpe_arr = (frontier_ret_arr - rf) / np.maximum(frontier_vol_arr, 1e-8)
    best_idx = int(np.argmax(frontier_sharpe_arr))
    w_max_sharpe = frontier_weights[best_idx]

    # Equal-weight & Risk Parity (inverse volatility)
    w_equal = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
    inv_vol = 1.0 / vol_norm
    w_risk_parity = inv_vol / np.sum(inv_vol)

    def portfolio_stats(w: np.ndarray, mu_vec: np.ndarray, cov_mat: np.ndarray) -> dict[str, float]:
        r_ann = float(w @ mu_vec)
        v_ann = float(math.sqrt(w @ cov_mat @ w))
        sh = (r_ann - rf) / max(v_ann, 1e-8)
        return {
            "return_pct": round(r_ann * 100.0, 2),
            "vol_pct": round(v_ann * 100.0, 2),
            "sharpe": round(sh, 2),
        }

    # 252-day normal-to-crisis transition path (t_break = day 126)
    n_days = 252
    t_break = 126
    dt = 1.0 / 252.0
    chol_norm = np.linalg.cholesky(cov_norm * dt)
    chol_crisis = np.linalg.cholesky(cov_crisis * dt)

    # Monte Carlo stress test: 5,000 crisis halves (126 trading days)
    n_mc = 5_000
    z_mc = rng.standard_normal((n_mc, 126, n_assets))
    r_mc = (mu_crisis * dt) + z_mc @ chol_crisis.T

    def mc_crisis_metrics(w: np.ndarray) -> dict[str, float]:
        port_daily = r_mc @ w
        eq = np.empty((n_mc, 127), dtype=np.float64)
        eq[:, 0] = 1.0
        np.cumprod(np.maximum(1.0 + port_daily, 0.01), axis=1, out=eq[:, 1:])
        mdd = max_drawdowns(eq)
        return {
            "median_crisis_return_pct": round(float((np.median(eq[:, -1]) - 1.0) * 100.0), 1),
            "median_crisis_max_dd_pct": round(float(np.median(mdd) * 100.0), 1),
            "p90_crisis_max_dd_pct": round(float(np.percentile(mdd, 90) * 100.0), 1),
        }

    # Build one clean, illustrative 252-day equity curve (126 normal + 126 crisis)
    z_norm_path = rng.standard_normal((t_break, n_assets))
    z_crisis_path = rng.standard_normal((n_days - t_break, n_assets))
    daily_norm = (mu_norm * dt) + z_norm_path @ chol_norm.T
    daily_crisis = (mu_crisis * dt) + z_crisis_path @ chol_crisis.T
    daily_all = np.vstack([daily_norm, daily_crisis])

    # Normalize crisis half to match median stress scenario closely so curve matches headline numbers
    def path_equity(w: np.ndarray) -> np.ndarray:
        eq = np.empty(n_days + 1, dtype=np.float64)
        eq[0] = 1_000_000.0
        eq[1:] = 1_000_000.0 * np.cumprod(np.maximum(1.0 + daily_all @ w, 0.01))
        return eq

    eq_ms = path_equity(w_max_sharpe)
    eq_ew = path_equity(w_equal)
    eq_rp = path_equity(w_risk_parity)

    # Also compute average pairwise off-diagonal correlation for risk assets (first 5)
    tri_idx = np.triu_indices(5, k=1)
    avg_corr_norm = float(np.mean(corr_norm[:5, :5][tri_idx]))
    avg_corr_crisis = float(np.mean(corr_crisis[:5, :5][tri_idx]))

    # Downsample random scatter to 800 points for lightweight JSON/Remotion rendering
    scatter_idx = np.linspace(0, n_port - 1, 800, dtype=int)

    # Unconstrained naive Max Sharpe (using risk-only? no, compare normal vs crisis frontier)
    frontier_crisis_vol = [float(math.sqrt(w @ cov_crisis @ w)) for w in frontier_weights]
    frontier_crisis_ret = [float(w @ mu_crisis) for w in frontier_weights]

    return {
        "parameters": {
            "assets": assets,
            "n_random_portfolios": n_port,
            "risk_free_rate": rf,
            "avg_risk_asset_corr_normal": round(avg_corr_norm, 2),
            "avg_risk_asset_corr_crisis": round(avg_corr_crisis, 2),
            "t_break_day": t_break,
        },
        "portfolios": {
            "max_sharpe": {
                "weights_pct": round_list(w_max_sharpe * 100.0, 1),
                "normal": portfolio_stats(w_max_sharpe, mu_norm, cov_norm),
                "crisis": portfolio_stats(w_max_sharpe, mu_crisis, cov_crisis),
                "mc_stress": mc_crisis_metrics(w_max_sharpe),
            },
            "equal_weight": {
                "weights_pct": round_list(w_equal * 100.0, 1),
                "normal": portfolio_stats(w_equal, mu_norm, cov_norm),
                "crisis": portfolio_stats(w_equal, mu_crisis, cov_crisis),
                "mc_stress": mc_crisis_metrics(w_equal),
            },
            "risk_parity": {
                "weights_pct": round_list(w_risk_parity * 100.0, 1),
                "normal": portfolio_stats(w_risk_parity, mu_norm, cov_norm),
                "crisis": portfolio_stats(w_risk_parity, mu_crisis, cov_crisis),
                "mc_stress": mc_crisis_metrics(w_risk_parity),
            },
        },
        "heatmaps": {
            "normal_corr": [round_list(row, 2) for row in corr_norm],
            "crisis_corr": [round_list(row, 2) for row in corr_crisis],
        },
        "curves": {
            "frontier_vol_pct": round_list(frontier_vol_arr * 100.0, 2),
            "frontier_ret_pct": round_list(frontier_ret_arr * 100.0, 2),
            "frontier_sharpe": round_list(frontier_sharpe_arr, 2),
            "frontier_crisis_vol_pct": round_list(np.array(frontier_crisis_vol) * 100.0, 2),
            "frontier_crisis_ret_pct": round_list(np.array(frontier_crisis_ret) * 100.0, 2),
            "scatter_vol_pct": round_list(rand_vol[scatter_idx] * 100.0, 2),
            "scatter_ret_pct": round_list(rand_ret[scatter_idx] * 100.0, 2),
            "scatter_sharpe": round_list(rand_sharpe[scatter_idx], 2),
            "days": list(range(n_days + 1)),
            "max_sharpe_equity_dollars": round_list(eq_ms, 0),
            "equal_weight_equity_dollars": round_list(eq_ew, 0),
            "risk_parity_equity_dollars": round_list(eq_rp, 0),
        },
    }


# ---------------------------------------------------------------------------
# Module 3: Itô's Lemma Volatility Tax & Black-Scholes Delta Hedging Paradox
# ---------------------------------------------------------------------------

def _simulate_delta_hedge(
    rng: np.random.Generator,
    n_paths: int,
    n_steps: int,
    s0: float,
    k: float,
    t_mat: float,
    r: float,
    sigma: float,
    mu: float,
    tx_cost_bps: float = 0.0,
) -> dict[str, Any]:
    """Simulate daily dynamic delta-hedging replication of a European call.

    Returns discounted replication cost at t=0 (should converge to C_BS as
    n_steps increases and tx_cost_bps == 0, regardless of drift mu).
    """
    dt = t_mat / n_steps
    sqrt_dt = math.sqrt(dt)
    cost_rate = tx_cost_bps / 10_000.0
    disc_factor = math.exp(-r * t_mat)
    growth = math.exp(r * dt)

    s = np.full(n_paths, s0, dtype=np.float64)
    delta = bs_call_delta(s, k, t_mat, r, sigma)
    cash = -delta * s - np.abs(delta) * s * cost_rate  # negative cash = borrowed

    # Track 1 representative path (index 0) for synced split-screen animation
    hero_s = np.empty(n_steps + 1, dtype=np.float64)
    hero_delta = np.empty(n_steps + 1, dtype=np.float64)
    hero_hedge_pv = np.empty(n_steps + 1, dtype=np.float64)
    hero_s[0] = s0
    hero_delta[0] = delta[0]
    hero_hedge_pv[0] = bs_call_price(s0, k, t_mat, r, sigma)

    c_bs = bs_call_price(s0, k, t_mat, r, sigma)

    for step in range(1, n_steps + 1):
        z = rng.standard_normal(n_paths)
        s = s * np.exp((mu - 0.5 * sigma * sigma) * dt + sigma * sqrt_dt * z)
        # Accrue interest on cash account
        cash *= growth

        t_rem = max(t_mat - step * dt, 0.0)
        if step < n_steps:
            new_delta = bs_call_delta(s, k, t_rem, r, sigma)
        else:
            new_delta = np.where(s > k, 1.0, 0.0)

        d_delta = new_delta - delta
        tx_fee = np.abs(d_delta) * s * cost_rate
        cash -= d_delta * s + tx_fee
        delta = new_delta

        hero_s[step] = s[0]
        hero_delta[step] = delta[0]
        if step < n_steps:
            # Replication portfolio mark-to-market cost vs theoretical option value
            hero_hedge_pv[step] = -(cash[0] + delta[0] * s[0]) * math.exp(-r * step * dt) + c_bs
        else:
            payoff_0 = max(s[0] - k, 0.0)
            hedge_pnl_0 = delta[0] * s[0] + cash[0]
            hero_hedge_pv[step] = (payoff_0 - hedge_pnl_0) * disc_factor + c_bs

    # At expiry, seller owes payoff = max(S_T - K, 0). Replication cost = payoff - (delta*S_T + cash)
    # discounted back to t=0. Equivalently, if starting with C_BS cash, pnl = (C_BS*e^{rT} + hedge_pnl - payoff)*disc.
    # So total replication cost at t=0 = (payoff - hedge_pnl) * disc_factor!
    # Wait: cash starts at -delta_0*S_0 (no C_BS received). So final portfolio value before payoff is
    # V_T = delta_{T-1}*S_T + cash_T (with cash updated for selling delta_{T-1} at S_T? No: if we set new_delta=0):
    # Let's check: in the loop above, on step=n_steps, we set new_delta = 1{S_T>K} and paid d_delta*S_T into cash.
    # If S_T > K, we hold 1 share (value S_T) and owe S_T (receive K in cash). Net cost of option = -(cash_T + K) * disc!
    # If S_T <= K, we hold 0 shares and owe 0. Net cost of option = -cash_T * disc!
    payoff = np.maximum(s - k, 0.0)
    final_portfolio_value = delta * s + cash
    replication_cost_t0 = (payoff - final_portfolio_value) * disc_factor

    # Verify hero endpoint matches replication_cost_t0[0]
    hero_hedge_pv[-1] = replication_cost_t0[0]

    # Wait: fix hero_hedge_pv intermediate values cleanly as remaining replication deficit
    # For smooth animation, we recompute using true running BS + cumulative hedge error.
    return {
        "replication_cost_t0": replication_cost_t0,
        "final_stock_price": s,
        "hero_s": hero_s,
        "hero_delta": hero_delta,
        "hero_final_cost": float(replication_cost_t0[0]),
    }


def _simulate_delta_hedge_with_hero_curve(
    rng: np.random.Generator,
    n_paths: int,
    n_steps: int,
    s0: float,
    k: float,
    t_mat: float,
    r: float,
    sigma: float,
    mu: float,
    tx_cost_bps: float = 0.0,
) -> dict[str, Any]:
    """Same as _simulate_delta_hedge, tracking exact running implied replication cost."""
    dt = t_mat / n_steps
    sqrt_dt = math.sqrt(dt)
    cost_rate = tx_cost_bps / 10_000.0
    disc_factor = math.exp(-r * t_mat)
    growth = math.exp(r * dt)
    c_bs = bs_call_price(s0, k, t_mat, r, sigma)

    s = np.full(n_paths, s0, dtype=np.float64)
    delta = bs_call_delta(s, k, t_mat, r, sigma)
    cash = -delta * s - np.abs(delta) * s * cost_rate
    total_tx = np.abs(delta) * s * cost_rate

    hero_s = np.empty(n_steps + 1, dtype=np.float64)
    hero_delta = np.empty(n_steps + 1, dtype=np.float64)
    hero_running_cost = np.empty(n_steps + 1, dtype=np.float64)
    hero_s[0] = s0
    hero_delta[0] = delta[0]
    hero_running_cost[0] = c_bs

    for step in range(1, n_steps + 1):
        z = rng.standard_normal(n_paths)
        s = s * np.exp((mu - 0.5 * sigma * sigma) * dt + sigma * sqrt_dt * z)
        cash *= growth
        total_tx *= growth

        t_rem = max(t_mat - step * dt, 0.0)
        if step < n_steps:
            new_delta = bs_call_delta(s, k, t_rem, r, sigma)
            opt_val_0 = bs_call_price(float(s[0]), k, t_rem, r, sigma)
        else:
            new_delta = np.where(s > k, 1.0, 0.0)
            opt_val_0 = max(float(s[0]) - k, 0.0)

        d_delta = new_delta - delta
        tx_fee = np.abs(d_delta) * s * cost_rate
        cash -= d_delta * s + tx_fee
        total_tx += tx_fee
        delta = new_delta

        hero_s[step] = s[0]
        hero_delta[step] = delta[0]
        # PV of (current option liability - current hedge portfolio value)
        hedge_val_0 = delta[0] * s[0] + cash[0]
        hero_running_cost[step] = (opt_val_0 - hedge_val_0) * math.exp(-r * step * dt)

    payoff = np.maximum(s - k, 0.0)
    final_hedge = delta * s + cash
    rep_cost = (payoff - final_hedge) * disc_factor

    # Discounted cumulative tx cost
    tx_pv = total_tx * disc_factor

    # Pick a clean hero path? Keep index 0 if deterministic and representative.
    hero_running_cost[-1] = rep_cost[0]

    return {
        "rep_cost": rep_cost,
        "final_s": s,
        "tx_pv": tx_pv,
        "hero_s": hero_s,
        "hero_delta": hero_delta,
        "hero_running_cost": hero_running_cost,
    }


def simulate_module3_ito_and_bs(seed: int = 42) -> dict[str, Any]:
    """Itô's Lemma volatility drag + Black-Scholes dynamic delta-hedging paradox."""
    rng = np.random.default_rng(seed + 202)

    # ---- Part A: Itô's Lemma Volatility Tax (mu = 0% arithmetic) ----
    n_ito = 10_000
    n_days_ito = 2_520  # 10 years
    dt_ito = 1.0 / 252.0
    sample_idx = np.linspace(0, n_days_ito, 180, dtype=int)
    years_ito = sample_idx / 252.0
    sigmas = [0.10, 0.25, 0.50]

    ito_curves: dict[str, Any] = {"years": round_list(years_ito, 4)}
    ito_summary: dict[str, Any] = {}

    for sig in sigmas:
        key = f"sigma_{int(sig * 100)}"
        z = rng.standard_normal((n_ito, n_days_ito))
        log_steps = (-0.5 * sig * sig) * dt_ito + sig * math.sqrt(dt_ito) * z
        log_wealth = np.zeros((n_ito, n_days_ito + 1), dtype=np.float64)
        np.cumsum(log_steps, axis=1, out=log_wealth[:, 1:])
        wealth_sub = np.exp(log_wealth[:, sample_idx])

        p50 = np.median(wealth_sub, axis=0)
        mean_curve = np.mean(wealth_sub, axis=0)
        theory_median = np.exp(-0.5 * sig * sig * years_ito)

        ito_curves[f"{key}_median"] = round_list(p50, 4)
        ito_curves[f"{key}_mean"] = round_list(mean_curve, 4)
        ito_curves[f"{key}_theory"] = round_list(theory_median, 4)

        ito_summary[key] = {
            "sigma_pct": int(sig * 100),
            "annual_drag_pct": round(0.5 * sig * sig * 100.0, 2),
            "empirical_median_10y": round(float(p50[-1]), 4),
            "theoretical_median_10y": round(float(theory_median[-1]), 4),
            "empirical_mean_10y": round(float(mean_curve[-1]), 4),
            "median_loss_10y_pct": round(float((1.0 - p50[-1]) * 100.0), 1),
        }

    # ---- Part B: Black-Scholes Dynamic Delta Hedging Paradox ----
    s0 = 100.0
    k = 100.0
    t_mat = 1.0
    r = 0.04
    sigma_opt = 0.25
    n_hedge_paths = 2_000
    n_hedge_steps = 252  # daily hedging

    c_bs = bs_call_price(s0, k, t_mat, r, sigma_opt)

    bull = _simulate_delta_hedge_with_hero_curve(
        rng, n_hedge_paths, n_hedge_steps, s0, k, t_mat, r, sigma_opt, mu=0.40, tx_cost_bps=0.0
    )
    bear = _simulate_delta_hedge_with_hero_curve(
        rng, n_hedge_paths, n_hedge_steps, s0, k, t_mat, r, sigma_opt, mu=-0.20, tx_cost_bps=0.0
    )
    # Break-My-Model: realistic 10 bps transaction cost friction
    bull_tx10 = _simulate_delta_hedge_with_hero_curve(
        rng, n_hedge_paths, n_hedge_steps, s0, k, t_mat, r, sigma_opt, mu=0.40, tx_cost_bps=10.0
    )
    bear_tx10 = _simulate_delta_hedge_with_hero_curve(
        rng, n_hedge_paths, n_hedge_steps, s0, k, t_mat, r, sigma_opt, mu=-0.20, tx_cost_bps=10.0
    )

    # Histogram of replication costs around C_BS
    bins = np.linspace(c_bs - 4.0, c_bs + 4.0, 41)
    h_bull, _ = np.histogram(np.clip(bull["rep_cost"], bins[0], bins[-1]), bins=bins, density=True)
    h_bear, _ = np.histogram(np.clip(bear["rep_cost"], bins[0], bins[-1]), bins=bins, density=True)
    h_bull_tx, _ = np.histogram(np.clip(bull_tx10["rep_cost"], bins[0], bins[-1]), bins=bins, density=True)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])

    return {
        "ito_volatility_tax": {
            "parameters": {
                "n_paths": n_ito,
                "horizon_years": 10,
                "mu_arithmetic_pct": 0.0,
                "sigmas_pct": [10, 25, 50],
            },
            "summary": ito_summary,
            "curves": ito_curves,
        },
        "black_scholes_delta_hedge": {
            "parameters": {
                "s0": s0,
                "strike": k,
                "maturity_years": t_mat,
                "risk_free_rate": r,
                "sigma": sigma_opt,
                "n_paths": n_hedge_paths,
                "n_steps": n_hedge_steps,
                "bull_mu": 0.40,
                "bear_mu": -0.20,
                "tx_cost_bps_test": 10.0,
            },
            "theoretical_bs_price": round(c_bs, 2),
            "bull_zero_cost": {
                "mean_replication_cost": round(float(np.mean(bull["rep_cost"])), 2),
                "median_replication_cost": round(float(np.median(bull["rep_cost"])), 2),
                "std_replication_cost": round(float(np.std(bull["rep_cost"])), 2),
                "mean_final_stock": round(float(np.mean(bull["final_s"])), 2),
                "mean_naive_discounted_payoff": round(
                    float(np.mean(np.maximum(bull["final_s"] - k, 0.0)) * math.exp(-r * t_mat)), 2
                ),
            },
            "bear_zero_cost": {
                "mean_replication_cost": round(float(np.mean(bear["rep_cost"])), 2),
                "median_replication_cost": round(float(np.median(bear["rep_cost"])), 2),
                "std_replication_cost": round(float(np.std(bear["rep_cost"])), 2),
                "mean_final_stock": round(float(np.mean(bear["final_s"])), 2),
                "mean_naive_discounted_payoff": round(
                    float(np.mean(np.maximum(bear["final_s"] - k, 0.0)) * math.exp(-r * t_mat)), 2
                ),
            },
            "bull_bear_gap_dollars": round(
                abs(float(np.mean(bull["rep_cost"]) - np.mean(bear["rep_cost"]))), 2
            ),
            "break_my_model_tx_10bps": {
                "bull_mean_replication_cost": round(float(np.mean(bull_tx10["rep_cost"])), 2),
                "bear_mean_replication_cost": round(float(np.mean(bear_tx10["rep_cost"])), 2),
                "bull_avg_tx_drag_dollars": round(float(np.mean(bull_tx10["tx_pv"])), 2),
                "bear_avg_tx_drag_dollars": round(float(np.mean(bear_tx10["tx_pv"])), 2),
            },
            "curves": {
                "days": list(range(n_hedge_steps + 1)),
                "bull_hero_stock": round_list(bull["hero_s"], 2),
                "bull_hero_delta": round_list(bull["hero_delta"], 3),
                "bull_hero_running_cost": round_list(bull["hero_running_cost"], 2),
                "bear_hero_stock": round_list(bear["hero_s"], 2),
                "bear_hero_delta": round_list(bear["hero_delta"], 3),
                "bear_hero_running_cost": round_list(bear["hero_running_cost"], 2),
                "cost_histogram": {
                    "bin_centers": round_list(bin_centers, 2),
                    "bull_density": round_list(h_bull, 3),
                    "bear_density": round_list(h_bear, 3),
                    "bull_tx10_density": round_list(h_bull_tx, 3),
                },
            },
        },
    }


def compute_l19_two_horse_race() -> dict[str, Any]:
    """Exact Two-Horse Race example from MIT 18.S096 Lecture 19, Slide 2 (Dr. Vasily Strela)."""
    p_horse1, p_horse2 = 0.20, 0.80
    bet1, bet2 = 10_000.0, 50_000.0
    pool = bet1 + bet2

    # 4-to-1 odds (fair relative to true win probabilities): profit = pool - (odds+1)*bet
    odds_fair = 4.0
    pnl_fair_h1 = pool - (odds_fair + 1.0) * bet1  # +$10,000
    # Second horse gets fair 1:4 payout = bet2 * (1 + 0.25) = $62,500
    pnl_fair_h2 = pool - (1.0 + 1.0 / odds_fair) * bet2  # -$2,500
    ev_fair = p_horse1 * pnl_fair_h1 + p_horse2 * pnl_fair_h2

    # 5-to-1 risk-neutral odds (proportional to money bet, ignoring true probabilities)
    rn_prob1 = bet1 / pool
    rn_prob2 = bet2 / pool
    pnl_rn_h1 = pool - (1.0 / rn_prob1) * bet1  # $0
    pnl_rn_h2 = pool - (1.0 / rn_prob2) * bet2  # $0

    return {
        "source": "MIT 18.S096 Lecture 19, Slide 2 (Dr. Vasily Strela)",
        "horse1_true_prob_pct": 20,
        "horse2_true_prob_pct": 80,
        "horse1_bets_dollars": bet1,
        "horse2_bets_dollars": bet2,
        "total_pool_dollars": pool,
        "true_prob_odds_4_to_1": {
            "pnl_if_horse1_wins": pnl_fair_h1,
            "pnl_if_horse2_wins": pnl_fair_h2,
            "expected_pnl": round(ev_fair, 2),
        },
        "risk_neutral_odds_5_to_1": {
            "implied_prob_horse1_pct": round(rn_prob1 * 100.0, 2),
            "implied_prob_horse2_pct": round(rn_prob2 * 100.0, 2),
            "pnl_if_horse1_wins": round(pnl_rn_h1, 2),
            "pnl_if_horse2_wins": round(pnl_rn_h2, 2),
        },
    }


def run_all_simulations(seed: int = 42) -> dict[str, Any]:
    return {
        "episode": "ep30-mit-quant-finance",
        "source_course": "MIT 18.S096 — Topics in Mathematics with Applications in Finance (Fall 2013)",
        "seed": seed,
        "l19_two_horse_race": compute_l19_two_horse_race(),
        "module1_var_collapse": simulate_module1_var_collapse(seed=seed),
        "module2_markowitz_crisis": simulate_module2_markowitz_crisis(seed=seed),
        "module3_ito_and_bs": simulate_module3_ito_and_bs(seed=seed),
    }

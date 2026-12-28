"""Backtest Episode 16: The Turn-of-the-Month ("Paycheck Effect") & Institutional Front-Running.

Strictly causal (zero-lookahead) empirical study across 77 years of real Yahoo Finance data:
1. S&P 500 (^GSPC, 1950-2026, 76.9 yrs): 3-era OOS decay & leftward alpha migration
   (Classic 4-day TOM [-1, +1..+3] vs. Front-Run [-5..-2] vs. Rest of Month), apples-to-apples at
   raw and 10% target volatility, plus 10-year rolling Sharpe crossover.
2. Dividend-Adjusted SPY (1993-2026) + 3-Month T-Bill Cash Yield (^IRX) & 0/2/5/10 bps fee sweep.
3. 77-Year Drifting Calendar Matrix (1950s-2020s x Day -5..+5) & 21-day Galton distribution shift.
4. Clean Single-Turn Micro-Windows:
   - Golden Era Winner (^GSPC Mar-Apr 1987, strictly 1 entry + 1 exit).
   - Modern Rebalance Ambush (SPY/TLT Jan-Feb 2024: Front-Run rally vs Jan 31 Day -1 sell-off).
5. Global & Small-Cap Verification (^RUT 1987-2026, IWM 2000-2026, Nikkei, DAX, FTSE 100, BTC-USD).
6. Midpoint Second Hook: Strictly Causal 60/40 Pension Rebalancing (SPY vs TLT, 2002-2026)
   using Month-to-Date performance strictly through Day -2 Close to predict Day -1 equity/bond flows.
7. Bond Duration Extension Mirror (TLT Day -2..-1 Long / Day +1..+3 Short) + Overnight vs. Intraday
   decomposition + Hourly 1h Microscope (SPY, IWM, TLT) with mandatory lag-1 vs lag-2 bounce checks.
8. Alternative Topic Probes (Sell in May & Golden Cross 50/200 over 1950-2026) for Gate 1 Matrix.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any
import numpy as np
import pandas as pd

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

EP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = EP_DIR / "data"
DAILY_DIR = DATA_DIR / "daily"
INTRADAY_DIR = DATA_DIR / "intraday"
OUT_JSON = DATA_DIR / "results.json"

INITIAL_CAPITAL = 10_000.0
TRADING_DAYS_PER_YEAR = 252.0


def load_ohlc(path: Path) -> pd.DataFrame:
    """Load cached OHLC CSV sorted ascending by timestamp."""
    df = pd.read_csv(path, index_col="Date")
    if "intraday" in str(path).lower():
        df.index = pd.to_datetime(df.index, utc=True)
    else:
        df.index = pd.to_datetime(df.index)
    return df.sort_index()


def norm_p_from_t(t_stat: float) -> float:
    """Two-sided large-sample normal p-value approximation via erfc (no scipy required)."""
    if not np.isfinite(t_stat):
        return 1.0
    return float(math.erfc(abs(float(t_stat)) / math.sqrt(2.0)))


def ttest_1samp(arr: np.ndarray | pd.Series) -> tuple[float, float]:
    """One-sample t-test against zero mean."""
    x = np.asarray(arr, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return 0.0, 1.0
    se = float(x.std(ddof=1)) / math.sqrt(len(x))
    if se <= 1e-15:
        return 0.0, 1.0
    t = float(x.mean()) / se
    return round(t, 4), round(norm_p_from_t(t), 6)


def ttest_2samp(a_in: np.ndarray | pd.Series, b_in: np.ndarray | pd.Series) -> tuple[float, float]:
    """Welch two-sample t-test comparing mean(a) - mean(b)."""
    a = np.asarray(a_in, dtype=float)
    b = np.asarray(b_in, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return 0.0, 1.0
    se = math.sqrt(float(a.var(ddof=1)) / len(a) + float(b.var(ddof=1)) / len(b))
    if se <= 1e-15:
        return 0.0, 1.0
    t = float(a.mean() - b.mean()) / se
    return round(t, 4), round(norm_p_from_t(t), 6)


def tag_month_days(df_in: pd.DataFrame) -> pd.DataFrame:
    """Tag each trading day with forward/backward monthly trading-day positions and O/C decomposition."""
    df = df_in[["Open", "High", "Low", "Close"]].dropna().copy()
    df["ret"] = df["Close"].pct_change()
    df["on_ret"] = df["Open"] / df["Close"].shift(1) - 1.0
    df["id_ret"] = df["Close"] / df["Open"] - 1.0
    df = df.dropna(subset=["ret"])
    df["ym"] = df.index.to_period("M")
    df["td_start"] = df.groupby("ym").cumcount() + 1
    df["td_len"] = df.groupby("ym")["ret"].transform("count")
    df["td_end"] = df["td_start"] - df["td_len"] - 1  # -1 = last trading day of month

    td_start = df["td_start"].values
    td_end = df["td_end"].values
    rel = np.zeros(len(df), dtype=int)
    for i in range(len(df)):
        if td_start[i] <= 5:
            rel[i] = int(td_start[i])
        elif td_end[i] >= -5:
            rel[i] = int(td_end[i])
    df["rel_day"] = rel
    return df


def compute_longest_underwater_years(equity: pd.Series, periods_per_year: float) -> float:
    """Longest continuous drawdown duration in years from high-water mark."""
    hwm = equity.cummax()
    uw = 0
    max_uw = 0
    for eq_v, hwm_v in zip(equity.values, hwm.values):
        if eq_v < hwm_v * 0.999999:
            uw += 1
            if uw > max_uw:
                max_uw = uw
        else:
            uw = 0
    return round(float(max_uw) / max(float(periods_per_year), 1.0), 2)


def compute_metrics(returns: pd.Series, periods_per_year: float = TRADING_DAYS_PER_YEAR) -> dict[str, Any]:
    """Compute canonical strategy metrics anchored to $10,000 starting equity."""
    r = returns.dropna()
    n = len(r)
    if n < 5:
        return {}
    eq = INITIAL_CAPITAL * (1.0 + r).cumprod()
    final_eq = float(eq.iloc[-1])
    total_ret_pct = (final_eq / INITIAL_CAPITAL - 1.0) * 100.0
    if isinstance(r.index, pd.DatetimeIndex) and len(r.index) >= 2:
        cal_days = (r.index[-1] - r.index[0]).total_seconds() / 86400.0
        years = cal_days / 365.25 if cal_days >= 30.0 else (n / periods_per_year)
    else:
        years = n / periods_per_year
    cagr_pct = ((final_eq / INITIAL_CAPITAL) ** (1.0 / years) - 1.0) * 100.0 if final_eq > 0 and years > 0 else -100.0
    std = float(r.std(ddof=1))
    ann_vol_pct = float(std * math.sqrt(periods_per_year) * 100.0)
    sharpe = float((r.mean() / std) * math.sqrt(periods_per_year)) if std > 1e-12 else 0.0
    dd = (eq / eq.cummax()) - 1.0
    max_dd_pct = float(dd.min() * 100.0)
    uw_years = compute_longest_underwater_years(eq, periods_per_year)
    return {
        "n_bars": int(n),
        "years": round(float(years), 2),
        "final_equity": round(float(final_eq), 2),
        "total_return_pct": round(float(total_ret_pct), 2),
        "cagr_pct": round(float(cagr_pct), 2),
        "ann_vol_pct": round(float(ann_vol_pct), 2),
        "sharpe_ratio": round(float(sharpe), 3),
        "max_drawdown_pct": round(float(max_dd_pct), 2),
        "longest_underwater_years": float(uw_years),
    }


def scale_to_target_vol(
    returns: pd.Series,
    target_ann_vol: float = 0.10,
    periods_per_year: float = TRADING_DAYS_PER_YEAR,
) -> tuple[pd.Series, float]:
    """Scale a return stream to a constant annualized target volatility."""
    r = returns.dropna()
    std = float(r.std(ddof=1))
    ann_vol = std * math.sqrt(periods_per_year)
    if ann_vol <= 1e-12:
        return r, 1.0
    scale = target_ann_vol / ann_vol
    return r * scale, float(scale)


def apply_position_returns(
    ret: pd.Series,
    pos: pd.Series,
    cost_bps: float = 0.0,
    cash_ret: pd.Series | None = None,
) -> pd.Series:
    """Compute strictly causal position returns net of one-way turnover friction."""
    p = pos.astype(float).reindex(ret.index).fillna(0.0)
    turns = p.diff().abs().fillna(p.abs())
    if cash_ret is None:
        gross = p * ret
    else:
        cr = cash_ret.reindex(ret.index).fillna(0.0)
        gross = p * ret + (1.0 - p) * cr
    return gross - turns * (cost_bps * 1e-4)


def downsample_indices(n: int, target_points: int = 240, required_indices: list[int] | None = None) -> list[int]:
    """Evenly sample series indices while preserving start, end, and key breakpoint indices."""
    if n <= target_points:
        return list(range(n))
    idx_set = set(np.linspace(0, n - 1, target_points, dtype=int).tolist())
    idx_set.add(0)
    idx_set.add(n - 1)
    if required_indices:
        for idx in required_indices:
            if 0 <= idx < n:
                idx_set.add(int(idx))
    return sorted(idx_set)


def build_sp500_77y_module(dg: pd.DataFrame) -> dict[str, Any]:
    """Module 1: 77-Year ^GSPC (1950-2026) OOS Era Analysis, 10% Vol Parity, and Rolling Sharpe."""
    print("[Module 1] Computing 77-Year S&P 500 Turn-of-the-Month migration...", flush=True)

    def _masks(sub: pd.DataFrame) -> dict[str, pd.Series]:
        tom4 = (sub["td_end"] == -1) | (sub["td_start"] <= 3)
        tom5 = (sub["td_end"] >= -2) | (sub["td_start"] <= 3)
        fr = sub["td_end"].isin([-5, -4, -3, -2])
        rest = ~tom4
        bh = pd.Series(True, index=sub.index)
        return {
            "buy_and_hold": bh,
            "classic_tom4": tom4,
            "tom5": tom5,
            "front_run": fr,
            "rest_of_month": rest,
        }

    eras = [
        ("full_1950_2026", "Full 77 Years (1950-2026)", "1950-01-01", "2026-12-31"),
        ("era1_1950_1987", "Pre-Publication (1950-1987)", "1950-01-01", "1987-12-31"),
        ("era2_1988_2005", "Post-Paper Transition (1988-2005)", "1988-01-01", "2005-12-31"),
        ("era3_2006_2026", "Algo Front-Running Era (2006-2026)", "2006-01-01", "2026-12-31"),
    ]

    era_results: dict[str, Any] = {}
    for key, label, s_dt, e_dt in eras:
        sub = dg.loc[s_dt:e_dt]
        masks = _masks(sub)
        bh_log_sum = float(np.log1p(sub["ret"]).sum())

        strat_block: dict[str, Any] = {}
        for s_name, mask in masks.items():
            pos = mask.astype(float)
            raw_0 = apply_position_returns(sub["ret"], pos, cost_bps=0.0)
            raw_2 = apply_position_returns(sub["ret"], pos, cost_bps=2.0)
            vol10_0, sc0 = scale_to_target_vol(raw_0, 0.10)
            vol10_2, sc2 = scale_to_target_vol(raw_2, 0.10)

            active_rets = sub.loc[mask, "ret"]
            t_zero, p_zero = ttest_1samp(active_rets)
            log_share = float(np.log1p(raw_0).sum()) / bh_log_sum * 100.0 if abs(bh_log_sum) > 1e-9 else 0.0

            strat_block[s_name] = {
                "raw_0bps": compute_metrics(raw_0),
                "raw_2bps": compute_metrics(raw_2),
                "vol10_0bps": {**compute_metrics(vol10_0), "vol_scale": round(sc0, 3)},
                "vol10_2bps": {**compute_metrics(vol10_2), "vol_scale": round(sc2, 3)},
                "active_days": int(mask.sum()),
                "exposure_pct": round(float(mask.mean() * 100.0), 1),
                "mean_bps_per_active_day": round(float(active_rets.mean() * 10000.0), 2),
                "win_rate_pct": round(float((active_rets > 0).mean() * 100.0), 2),
                "t_stat_vs_zero": t_zero,
                "p_value_vs_zero": p_zero,
                "share_of_log_return_pct": round(log_share, 1),
            }

        t_diff, p_diff = ttest_2samp(sub.loc[masks["classic_tom4"], "ret"], sub.loc[masks["rest_of_month"], "ret"])
        t_fr_diff, p_fr_diff = ttest_2samp(sub.loc[masks["front_run"], "ret"], sub.loc[masks["classic_tom4"], "ret"])

        # Cost sensitivity on full 77y and era3 for classic_tom4 & front_run
        cost_sweep = {}
        for s_target in ("classic_tom4", "front_run"):
            m_pos = masks[s_target].astype(float)
            cost_sweep[s_target] = {}
            for bps in (0, 2, 5, 10):
                rn = apply_position_returns(sub["ret"], m_pos, cost_bps=float(bps))
                rn_10, _ = scale_to_target_vol(rn, 0.10)
                cost_sweep[s_target][f"{bps}bps"] = {
                    "raw": compute_metrics(rn),
                    "vol10": compute_metrics(rn_10),
                }

        era_results[key] = {
            "label": label,
            "start": str(sub.index[0].date()),
            "end": str(sub.index[-1].date()),
            "strategies": strat_block,
            "tom4_vs_rest_t": t_diff,
            "tom4_vs_rest_p": p_diff,
            "front_run_vs_tom4_t": t_fr_diff,
            "front_run_vs_tom4_p": p_fr_diff,
            "cost_sweep": cost_sweep,
        }

    # Build full 77-year continuous series (raw and constant full-sample 10%-vol scaled)
    full_masks = _masks(dg)
    r_bh_raw = dg["ret"]
    r_tom4_raw = apply_position_returns(dg["ret"], full_masks["classic_tom4"].astype(float), cost_bps=0.0)
    r_fr_raw = apply_position_returns(dg["ret"], full_masks["front_run"].astype(float), cost_bps=0.0)
    r_rest_raw = apply_position_returns(dg["ret"], full_masks["rest_of_month"].astype(float), cost_bps=0.0)

    r_bh_10, _ = scale_to_target_vol(r_bh_raw, 0.10)
    r_tom4_10, _ = scale_to_target_vol(r_tom4_raw, 0.10)
    r_fr_10, _ = scale_to_target_vol(r_fr_raw, 0.10)
    r_rest_10, _ = scale_to_target_vol(r_rest_raw, 0.10)

    eq_bh_raw = INITIAL_CAPITAL * (1.0 + r_bh_raw).cumprod()
    eq_tom4_raw = INITIAL_CAPITAL * (1.0 + r_tom4_raw).cumprod()
    eq_bh_10 = INITIAL_CAPITAL * (1.0 + r_bh_10).cumprod()
    eq_tom4_10 = INITIAL_CAPITAL * (1.0 + r_tom4_10).cumprod()
    eq_fr_10 = INITIAL_CAPITAL * (1.0 + r_fr_10).cumprod()
    eq_rest_10 = INITIAL_CAPITAL * (1.0 + r_rest_10).cumprod()

    dd_bh = (eq_bh_10 / eq_bh_10.cummax() - 1.0) * 100.0
    dd_tom4 = (eq_tom4_10 / eq_tom4_10.cummax() - 1.0) * 100.0

    # Key era transition dates
    idx_1988 = int(dg.index.searchsorted(pd.Timestamp("1988-01-01")))
    idx_2006 = int(dg.index.searchsorted(pd.Timestamp("2006-01-01")))
    sampled_idx = downsample_indices(len(dg), target_points=260, required_indices=[idx_1988, idx_2006])

    sp500_series = []
    for i in sampled_idx:
        dt = dg.index[i]
        era_i = 0 if dt.year <= 1987 else (1 if dt.year <= 2005 else 2)
        sp500_series.append(
            {
                "date": str(dt.date()),
                "era_idx": era_i,
                "bh_raw": round(float(eq_bh_raw.iloc[i]), 2),
                "tom4_raw": round(float(eq_tom4_raw.iloc[i]), 2),
                "bh_10v": round(float(eq_bh_10.iloc[i]), 2),
                "tom4_10v": round(float(eq_tom4_10.iloc[i]), 2),
                "front_run_10v": round(float(eq_fr_10.iloc[i]), 2),
                "rest_10v": round(float(eq_rest_10.iloc[i]), 2),
                "bh_dd_pct": round(float(dd_bh.iloc[i]), 2),
                "tom4_dd_pct": round(float(dd_tom4.iloc[i]), 2),
            }
        )

    # 10-year (2520 trading days) rolling Sharpe ratio (starts ~1960)
    win = 2520
    sh_bh = (r_bh_raw.rolling(win).mean() / r_bh_raw.rolling(win).std(ddof=1)) * math.sqrt(252.0)
    sh_tom4 = (r_tom4_raw.rolling(win).mean() / r_tom4_raw.rolling(win).std(ddof=1)) * math.sqrt(252.0)
    sh_fr = (r_fr_raw.rolling(win).mean() / r_fr_raw.rolling(win).std(ddof=1)) * math.sqrt(252.0)
    sh_df = pd.DataFrame({"bh": sh_bh, "tom4": sh_tom4, "fr": sh_fr}).dropna()
    sh_idx = downsample_indices(len(sh_df), target_points=220)
    rolling_sharpe_series = [
        {
            "date": str(sh_df.index[i].date()),
            "bh_sharpe": round(float(sh_df["bh"].iloc[i]), 3),
            "tom4_sharpe": round(float(sh_df["tom4"].iloc[i]), 3),
            "front_run_sharpe": round(float(sh_df["fr"].iloc[i]), 3),
        }
        for i in sh_idx
    ]

    # Modern Era 3 (2006-2026) rebased $10,000 comparison at identical 10% vol
    dg_e3 = dg.loc["2006-01-01":]
    m_e3 = _masks(dg_e3)
    e3_bh_10, _ = scale_to_target_vol(dg_e3["ret"], 0.10)
    e3_t4_10, _ = scale_to_target_vol(apply_position_returns(dg_e3["ret"], m_e3["classic_tom4"].astype(float), 0.0), 0.10)
    e3_fr_10, _ = scale_to_target_vol(apply_position_returns(dg_e3["ret"], m_e3["front_run"].astype(float), 0.0), 0.10)
    eq_e3_bh = INITIAL_CAPITAL * (1.0 + e3_bh_10).cumprod()
    eq_e3_t4 = INITIAL_CAPITAL * (1.0 + e3_t4_10).cumprod()
    eq_e3_fr = INITIAL_CAPITAL * (1.0 + e3_fr_10).cumprod()
    e3_idx = downsample_indices(len(dg_e3), target_points=200)
    era3_series = [
        {
            "date": str(dg_e3.index[i].date()),
            "bh_10v": round(float(eq_e3_bh.iloc[i]), 2),
            "tom4_10v": round(float(eq_e3_t4.iloc[i]), 2),
            "front_run_10v": round(float(eq_e3_fr.iloc[i]), 2),
        }
        for i in e3_idx
    ]

    return {
        "metadata": {
            "ticker": "^GSPC",
            "note": "Price index (excludes dividends) used for 1950-2026 longevity; compared apples-to-apples at 10% target volatility. See spy_total_return_33y for dividend-adjusted SPY + T-Bills.",
        },
        "eras": era_results,
        "sp500_77y_series": sp500_series,
        "era3_2006_2026_series": era3_series,
        "rolling_sharpe_series": rolling_sharpe_series,
    }


def build_spy_total_return_module(ds: pd.DataFrame, dg: pd.DataFrame, irx_df: pd.DataFrame) -> dict[str, Any]:
    """Module 2: Dividend-Adjusted SPY (1993-2026) + T-Bill Cash Yield (^IRX) & Fee Sweep."""
    print("[Module 2] Computing Dividend-Adjusted SPY + T-Bill Cash Yield (1993-2026)...", flush=True)
    rf_annual = (irx_df["Close"].dropna() / 100.0).clip(lower=0.0)
    rf_daily = rf_annual / TRADING_DAYS_PER_YEAR

    def _run_cash_suite(df: pd.DataFrame) -> dict[str, Any]:
        rf = rf_daily.reindex(df.index).ffill().fillna(0.0)
        tom4 = ((df["td_end"] == -1) | (df["td_start"] <= 3)).astype(float)
        tom5 = ((df["td_end"] >= -2) | (df["td_start"] <= 3)).astype(float)
        fr = df["td_end"].isin([-5, -4, -3, -2]).astype(float)
        rest = (1.0 - tom4).astype(float)

        out: dict[str, Any] = {
            "buy_and_hold": compute_metrics(df["ret"]),
            "tom4_0pct_cash_0bps": compute_metrics(apply_position_returns(df["ret"], tom4, 0.0, None)),
            "tom4_0pct_cash_2bps": compute_metrics(apply_position_returns(df["ret"], tom4, 2.0, None)),
            "tom5_tbill_2bps": compute_metrics(apply_position_returns(df["ret"], tom5, 2.0, rf)),
            "front_run_tbill_2bps": compute_metrics(apply_position_returns(df["ret"], fr, 2.0, rf)),
            "rest_of_month_0pct_cash": compute_metrics(apply_position_returns(df["ret"], rest, 0.0, None)),
            "tom4_tbill_cost_sweep": {},
        }
        for bps in (0, 2, 5, 10):
            rn = apply_position_returns(df["ret"], tom4, float(bps), rf)
            out["tom4_tbill_cost_sweep"][f"{bps}bps"] = compute_metrics(rn)
        return out

    spy_res = _run_cash_suite(ds)

    # Era breakdown on SPY (1993-2005 vs 2006-2026)
    spy_eras = {}
    for k, s_dt, e_dt in [("1993_2005", "1993-01-01", "2005-12-31"), ("2006_2026", "2006-01-01", "2026-12-31")]:
        spy_eras[k] = _run_cash_suite(ds.loc[s_dt:e_dt])

    # Explicit GSPC 1960-2026 T-bill reference (with explicit price-index caveat)
    dg_60 = dg.loc["1960-01-04":].copy()
    gspc_60 = _run_cash_suite(dg_60)

    return {
        "spy_1993_2026": {
            "start": str(ds.index[0].date()),
            "end": str(ds.index[-1].date()),
            "auto_adjust_total_return": True,
            **spy_res,
        },
        "spy_eras": spy_eras,
        "gspc_1960_2026_tbill_caveat": {
            "price_index_only": True,
            "note": "^GSPC excludes dividends (~2-3% annual drag vs Buy & Hold total return); shown separately for historical T-bill comparison only.",
            **gspc_60,
        },
    }


def build_heatmap_module(dg: pd.DataFrame) -> dict[str, Any]:
    """Module 3: 77-Year Drifting Calendar Matrix (1950s..2020s x Day -5..+5) & 21-Day Histogram."""
    print("[Module 3] Building 77-Year Drifting Calendar Matrix...", flush=True)
    df = dg.copy()
    df["decade"] = (df.index.year // 10) * 10
    rel_cols = [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5]
    pos_map = {-5: -5, -4: -4, -3: -3, -2: -2, -1: -1, 1: 0, 2: 1, 3: 2, 4: 3, 5: 4}

    decades_out: list[dict[str, Any]] = []
    for dec, g in df.groupby("decade"):
        days_map: dict[str, Any] = {}
        pos_weights: dict[int, float] = {}
        for k in rel_cols:
            sub_k = g[g["td_end"] == k]["ret"] if k < 0 else g[g["td_start"] == k]["ret"]
            mean_bps = float(sub_k.mean() * 10000.0) if len(sub_k) > 0 else 0.0
            win_pct = float((sub_k > 0).mean() * 100.0) if len(sub_k) > 0 else 0.0
            days_map[str(k)] = {
                "mean_bps": round(mean_bps, 2),
                "win_rate_pct": round(win_pct, 1),
                "n_obs": int(len(sub_k)),
            }
            pos_weights[k] = max(0.0, mean_bps)

        sw = sum(pos_weights.values())
        centroid = sum(pos_map[k] * pos_weights[k] for k in rel_cols) / sw if sw > 0 else 0.0
        classic4_sum = sum(days_map[str(k)]["mean_bps"] for k in (-1, 1, 2, 3))
        fr_sum = sum(days_map[str(k)]["mean_bps"] for k in (-5, -4, -3, -2))
        mid_sub = g[g["rel_day"] == 0]["ret"]

        decades_out.append(
            {
                "decade": f"{int(dec)}s",
                "decade_start_year": int(dec),
                "n_days": int(len(g)),
                "days": days_map,
                "classic4_sum_bps": round(classic4_sum, 1),
                "front_run_sum_bps": round(fr_sum, 1),
                "day_minus1_bps": days_map["-1"]["mean_bps"],
                "mid_month_avg_bps": round(float(mid_sub.mean() * 10000.0), 2),
                "centroid_offset_from_day1": round(float(centroid), 2),
            }
        )

    # 1950-1987 vs 2006-2026 relative-day wave & 21-trading-day calendar histogram
    era_profiles: dict[str, Any] = {}
    for key, s_dt, e_dt in [("era1_1950_1987", "1950-01-01", "1987-12-31"), ("era3_2006_2026", "2006-01-01", "2026-12-31")]:
        sub = df.loc[s_dt:e_dt]
        rel_prof = []
        for k in rel_cols:
            sk = sub[sub["td_end"] == k]["ret"] if k < 0 else sub[sub["td_start"] == k]["ret"]
            rel_prof.append(
                {
                    "rel_day": k,
                    "label": f"D{k:+d}",
                    "mean_bps": round(float(sk.mean() * 10000.0), 2),
                    "win_rate_pct": round(float((sk > 0).mean() * 100.0), 1),
                }
            )
        # Map month days into canonical 21-bin turn-centered bar (td_start 1..10, mid, td_end -10..-1)
        # Or strictly trading-day-of-month 1..21 for Galton visual
        td_prof = []
        for d_idx in range(1, 22):
            sd = sub[sub["td_start"] == d_idx]["ret"]
            td_prof.append(
                {
                    "td_of_month": d_idx,
                    "mean_bps": round(float(sd.mean() * 10000.0), 2),
                    "is_classic_tom": d_idx in (1, 2, 3, 21),
                }
            )
        era_profiles[key] = {"relative_window": rel_prof, "trading_day_1_to_21": td_prof}

    return {
        "decades": decades_out,
        "era_profiles": era_profiles,
        "total_months_1950_2026": int(df["ym"].nunique()),
    }


def build_micro_windows(dg: pd.DataFrame, ds: pd.DataFrame, dt: pd.DataFrame) -> dict[str, Any]:
    """Module 4: Clean 1987 Golden Era Single-Turn Winner + Jan 2024 Rebalance Ambush."""
    print("[Module 4] Building Clean 1987 Winner & 2024 Rebalance Ambush micro-windows...", flush=True)

    # 1. Clean 1987 Winner (^GSPC): 1987-03-09 through 1987-04-13
    # Mar 2,3,4 were Day +1,+2,+3; Mar 31 is Day -1 (entry after Mar 30 close); Apr 1,2,3 are Day +1,+2,+3 (exit after Apr 3 close).
    w87 = dg.loc["1987-03-09":"1987-04-13"].copy()
    pos87 = ((w87.index >= "1987-03-31") & (w87.index <= "1987-04-03")).astype(int)
    eq87 = 1.0
    micro_87 = []
    for i in range(len(w87)):
        r = float(w87["ret"].iloc[i])
        p = int(pos87[i])
        if p == 1:
            eq87 *= 1.0 + r
        micro_87.append(
            {
                "date": str(w87.index[i].date()),
                "close": round(float(w87["Close"].iloc[i]), 2),
                "ret_pct": round(r * 100.0, 2),
                "td_start": int(w87["td_start"].iloc[i]),
                "td_end": int(w87["td_end"].iloc[i]),
                "pos": p,
                "cum_pnl_pct": round((eq87 - 1.0) * 100.0, 2),
            }
        )

    # 2. Modern 2024 Rebalance Ambush (SPY vs TLT, 2024-01-02 through 2024-02-06)
    w24 = pd.DataFrame(
        {
            "spy_close": ds["Close"],
            "spy_ret": ds["ret"],
            "tlt_close": dt["Close"],
            "tlt_ret": dt["ret"],
            "td_start": ds["td_start"],
            "td_end": ds["td_end"],
        }
    ).loc["2024-01-02":"2024-02-06"].dropna()

    jan_only = w24.loc["2024-01-02":"2024-01-31"]
    jan_early = jan_only[jan_only["td_end"] <= -2]
    jan_fr = jan_only[jan_only["td_end"].isin([-5, -4, -3, -2])]
    jan_d1 = jan_only[jan_only["td_end"] == -1].iloc[0]

    mtd_spy_pct = ((1.0 + jan_early["spy_ret"]).prod() - 1.0) * 100.0
    mtd_tlt_pct = ((1.0 + jan_early["tlt_ret"]).prod() - 1.0) * 100.0
    fr_spy_pct = ((1.0 + jan_fr["spy_ret"]).prod() - 1.0) * 100.0

    # Normalize both to 100 at start of Jan 2024
    spy_idx = 100.0 * (w24["spy_close"] / w24["spy_close"].iloc[0])
    tlt_idx = 100.0 * (w24["tlt_close"] / w24["tlt_close"].iloc[0])
    micro_24_bars = []
    for i in range(len(w24)):
        dt_i = w24.index[i]
        micro_24_bars.append(
            {
                "date": str(dt_i.date()),
                "td_start": int(w24["td_start"].iloc[i]),
                "td_end": int(w24["td_end"].iloc[i]),
                "spy_idx": round(float(spy_idx.iloc[i]), 2),
                "tlt_idx": round(float(tlt_idx.iloc[i]), 2),
                "spy_ret_pct": round(float(w24["spy_ret"].iloc[i] * 100.0), 2),
                "tlt_ret_pct": round(float(w24["tlt_ret"].iloc[i] * 100.0), 2),
                "is_front_run": bool(dt_i.month == 1 and w24["td_end"].iloc[i] in (-5, -4, -3, -2)),
                "is_rebalance_day": bool(str(dt_i.date()) == str(jan_only[jan_only["td_end"] == -1].index[0].date())),
            }
        )

    return {
        "micro_trade_1987": micro_87,
        "micro_trade_1987_summary": {
            "window_start": str(w87.index[0].date()),
            "window_end": str(w87.index[-1].date()),
            "entry_signal_date": "1987-03-30",
            "active_start": "1987-03-31",
            "exit_date": "1987-04-03",
            "pre_entry_return_pct": round(float((w87.loc["1987-03-30", "Close"] / w87.iloc[0]["Close"] - 1.0) * 100.0), 2),
            "net_return_pct": micro_87[-1]["cum_pnl_pct"],
            "all_4_days_positive": bool(all(r["ret_pct"] > 0 for r in micro_87 if r["pos"] == 1)),
        },
        "micro_trade_2024": {
            "bars": micro_24_bars,
            "jan_mtd_thru_day_m2_spy_pct": round(float(mtd_spy_pct), 2),
            "jan_mtd_thru_day_m2_tlt_pct": round(float(mtd_tlt_pct), 2),
            "jan_front_run_spy_pct": round(float(fr_spy_pct), 2),
            "rebalance_day_date": str(jan_only[jan_only["td_end"] == -1].index[0].date()),
            "rebalance_day_spy_ret_pct": round(float(jan_d1["spy_ret"] * 100.0), 2),
            "rebalance_day_tlt_ret_pct": round(float(jan_d1["tlt_ret"] * 100.0), 2),
        },
    }


def build_global_migration_module(
    dg: pd.DataFrame,
    dr: pd.DataFrame,
    di: pd.DataFrame,
    dn: pd.DataFrame,
    ddax: pd.DataFrame,
    df_uk: pd.DataFrame,
    dbtc: pd.DataFrame,
) -> dict[str, Any]:
    """Module 5: 5-Market Global Confirmation + Small-Cap IWM Duel + Crypto Control."""
    print("[Module 5] Computing 5-Market Global & Small-Cap Alpha Migration...", flush=True)

    specs = [
        ("SP500", "^GSPC (US Large)", dg, [("early", "1950-01-01", "1987-12-31"), ("modern", "2006-01-01", "2026-12-31")]),
        ("RUT", "^RUT (US Small Cap)", dr, [("early", "1987-09-10", "1999-12-31"), ("modern", "2013-01-01", "2026-12-31")]),
        ("IWM", "IWM (Small Cap ETF)", di, [("early", "2000-05-26", "2012-12-31"), ("modern", "2013-01-01", "2026-12-31")]),
        ("NIKKEI", "^N225 (Japan)", dn, [("early", "1965-01-05", "1989-12-31"), ("modern", "2013-01-01", "2026-12-31")]),
        ("DAX", "^GDAXI (Germany)", ddax, [("early", "1987-12-30", "1999-12-31"), ("modern", "2013-01-01", "2026-12-31")]),
        ("FTSE", "^FTSE (UK)", df_uk, [("early", "1984-01-01", "1999-12-31"), ("modern", "2013-01-01", "2026-12-31")]),
        ("BTC", "BTC-USD (24/7 Crypto)", dbtc, [("early", "2014-09-17", "2019-12-31"), ("modern", "2020-01-01", "2026-12-31")]),
    ]

    markets_summary: dict[str, Any] = {}
    for code, label, df_m, era_list in specs:
        ppy = 365.0 if code == "BTC" else TRADING_DAYS_PER_YEAR
        era_out = {}
        for e_key, s_dt, e_dt in era_list:
            sub = df_m.loc[s_dt:e_dt]
            tom4 = ((sub["td_end"] == -1) | (sub["td_start"] <= 3)).astype(float)
            fr = sub["td_end"].isin([-5, -4, -3, -2]).astype(float)
            r_tom4 = apply_position_returns(sub["ret"], tom4, 0.0)
            r_fr = apply_position_returns(sub["ret"], fr, 0.0)
            r_tom4_2b = apply_position_returns(sub["ret"], tom4, 2.0)
            r_fr_2b = apply_position_returns(sub["ret"], fr, 2.0)
            t_fr, p_fr = ttest_1samp(sub.loc[fr > 0, "ret"])
            t_t4, p_t4 = ttest_1samp(sub.loc[tom4 > 0, "ret"])
            d_m1 = sub.loc[sub["td_end"] == -1, "ret"]
            d_p1 = sub.loc[sub["td_start"] == 1, "ret"]
            era_out[e_key] = {
                "period": f"{str(sub.index[0].date())[:4]}-{str(sub.index[-1].date())[:4]}",
                "classic_tom4_0bps": compute_metrics(r_tom4, periods_per_year=ppy),
                "classic_tom4_2bps": compute_metrics(r_tom4_2b, periods_per_year=ppy),
                "front_run_0bps": compute_metrics(r_fr, periods_per_year=ppy),
                "front_run_2bps": compute_metrics(r_fr_2b, periods_per_year=ppy),
                "tom4_t_stat": t_t4,
                "tom4_p_val": p_t4,
                "front_run_t_stat": t_fr,
                "front_run_p_val": p_fr,
                "day_minus1_bps": round(float(d_m1.mean() * 10000.0), 2),
                "day_plus1_bps": round(float(d_p1.mean() * 10000.0), 2),
            }
        markets_summary[code] = {"label": label, **era_out}

    # Full IWM (2000-2026) duel: Classic TOM4 vs Front-Run (-5..-2) vs Buy & Hold
    tom4_i = ((di["td_end"] == -1) | (di["td_start"] <= 3)).astype(float)
    fr_i = di["td_end"].isin([-5, -4, -3, -2]).astype(float)
    r_i_bh = di["ret"]
    r_i_tom4_2b = apply_position_returns(di["ret"], tom4_i, 2.0)
    r_i_fr_2b = apply_position_returns(di["ret"], fr_i, 2.0)
    r_i_tom4_10v, _ = scale_to_target_vol(r_i_tom4_2b, 0.10)
    r_i_fr_10v, _ = scale_to_target_vol(r_i_fr_2b, 0.10)
    r_i_bh_10v, _ = scale_to_target_vol(r_i_bh, 0.10)

    eq_i_bh = INITIAL_CAPITAL * (1.0 + r_i_bh).cumprod()
    eq_i_t4 = INITIAL_CAPITAL * (1.0 + r_i_tom4_2b).cumprod()
    eq_i_fr = INITIAL_CAPITAL * (1.0 + r_i_fr_2b).cumprod()
    eq_i_t4_10 = INITIAL_CAPITAL * (1.0 + r_i_tom4_10v).cumprod()
    eq_i_fr_10 = INITIAL_CAPITAL * (1.0 + r_i_fr_10v).cumprod()

    iwm_idx = downsample_indices(len(di), target_points=220)
    iwm_series = [
        {
            "date": str(di.index[i].date()),
            "bh_raw": round(float(eq_i_bh.iloc[i]), 2),
            "tom4_2bps": round(float(eq_i_t4.iloc[i]), 2),
            "front_run_2bps": round(float(eq_i_fr.iloc[i]), 2),
            "tom4_10v": round(float(eq_i_t4_10.iloc[i]), 2),
            "front_run_10v": round(float(eq_i_fr_10.iloc[i]), 2),
        }
        for i in iwm_idx
    ]

    return {
        "markets": markets_summary,
        "iwm_2000_2026_summary": {
            "bh": compute_metrics(r_i_bh),
            "classic_tom4_2bps": compute_metrics(r_i_tom4_2b),
            "front_run_2bps": compute_metrics(r_i_fr_2b),
            "bh_10v": compute_metrics(r_i_bh_10v),
            "classic_tom4_10v": compute_metrics(r_i_tom4_10v),
            "front_run_10v": compute_metrics(r_i_fr_10v),
        },
        "iwm_duel_series": iwm_series,
    }


def compute_causal_rebalance_positions(spy_ret: pd.Series, tlt_ret: pd.Series) -> tuple[pd.Series, pd.DataFrame]:
    """Strictly causal 60/40 Day -1 rebalance switch using MTD spread through Day -2 Close."""
    both = pd.DataFrame({"spy": spy_ret, "tlt": tlt_ret}).dropna()
    both["ym"] = both.index.to_period("M")
    both["td_start"] = both.groupby("ym").cumcount() + 1
    both["td_len"] = both.groupby("ym")["spy"].transform("count")
    both["td_end"] = both["td_start"] - both["td_len"] - 1

    pos = pd.Series(0.0, index=both.index)
    month_rows: list[dict[str, Any]] = []
    for ym, g in both.groupby("ym"):
        early = g[g["td_end"] <= -2]
        d1 = g[g["td_end"] == -1]
        if len(early) >= 5 and len(d1) == 1:
            mtd_spy = float((1.0 + early["spy"]).prod() - 1.0)
            mtd_tlt = float((1.0 + early["tlt"]).prod() - 1.0)
            mtd_diff = mtd_spy - mtd_tlt
            idx = d1.index[0]
            # If Stocks outperformed Bonds MTD -> pensions must sell Stocks & buy Bonds on Day -1
            pos.loc[idx] = -1.0 if mtd_diff > 0.0 else 1.0
            month_rows.append(
                {
                    "ym": str(ym),
                    "date": str(idx.date()),
                    "year": int(idx.year),
                    "qend": bool(idx.month in (3, 6, 9, 12)),
                    "mtd_spy_pct": round(mtd_spy * 100.0, 2),
                    "mtd_tlt_pct": round(mtd_tlt * 100.0, 2),
                    "mtd_diff_pct": round(mtd_diff * 100.0, 2),
                    "day_m1_spy_pct": round(float(d1["spy"].iloc[0] * 100.0), 3),
                    "day_m1_tlt_pct": round(float(d1["tlt"].iloc[0] * 100.0), 3),
                    "signal": int(pos.loc[idx]),
                }
            )
    return pos, pd.DataFrame(month_rows)


def build_pension_rebalance_module(ds: pd.DataFrame, dt: pd.DataFrame) -> dict[str, Any]:
    """Module 6: Strictly Causal 60/40 Pension Rebalancing Bomb (SPY vs TLT, 2002-2026)."""
    print("[Module 6] Computing Strictly Causal 60/40 Pension Rebalancing (SPY vs TLT)...", flush=True)
    pos, rdf = compute_causal_rebalance_positions(ds["ret"], dt["ret"])
    both = pd.DataFrame({"spy": ds["ret"], "tlt": dt["ret"]}).dropna()

    up = rdf[rdf["mtd_diff_pct"] > 0.0]
    dn = rdf[rdf["mtd_diff_pct"] <= 0.0]
    t_spread, p_spread = ttest_2samp(dn["day_m1_spy_pct"], up["day_m1_spy_pct"])
    r_corr = float(np.corrcoef(rdf["mtd_diff_pct"], rdf["day_m1_spy_pct"])[0, 1])

    big_up = rdf[rdf["mtd_diff_pct"] > 3.0]
    big_dn = rdf[rdf["mtd_diff_pct"] < -3.0]
    t_big, p_big = ttest_2samp(big_dn["day_m1_spy_pct"], big_up["day_m1_spy_pct"])

    # Causal Day -1 Rebalance Switch strategy across 0/2/5/10 bps
    switch_sweep: dict[str, Any] = {}
    r_switch_2bps = None
    for bps in (0, 2, 5, 10):
        # Trading Day -1 only (enter Close Day -2, exit Close Day -1 -> 2 one-way turns per active day)
        turns = pos.diff().abs().fillna(pos.abs())
        r_sw = pos * both["spy"] - turns * (float(bps) * 1e-4)
        active = r_sw[pos != 0.0]
        t_sw, p_sw = ttest_1samp(active)
        m_sw = compute_metrics(r_sw)
        m_sw["n_trades"] = int((pos != 0.0).sum())
        m_sw["mean_bps_per_trade"] = round(float(active.mean() * 10000.0), 2)
        m_sw["win_rate_pct"] = round(float((active > 0).mean() * 100.0), 2)
        m_sw["t_stat"] = t_sw
        m_sw["p_value"] = p_sw
        switch_sweep[f"{bps}bps"] = m_sw
        if bps == 2:
            r_switch_2bps = r_sw

    # Also test buying SPY Day -1 blindly vs Conditional Switch
    blind_d1 = (pos != 0.0).astype(float)
    r_blind = apply_position_returns(both["spy"], blind_d1, cost_bps=2.0)

    eq_sw = INITIAL_CAPITAL * (1.0 + r_switch_2bps).cumprod()
    eq_bl = INITIAL_CAPITAL * (1.0 + r_blind).cumprod()
    sw_idx = downsample_indices(len(both), target_points=200)
    switch_series = [
        {
            "date": str(both.index[i].date()),
            "switch_2bps": round(float(eq_sw.iloc[i]), 2),
            "blind_day_m1_2bps": round(float(eq_bl.iloc[i]), 2),
        }
        for i in sw_idx
    ]

    return {
        "n_months": int(len(rdf)),
        "start": str(both.index[0].date()),
        "end": str(both.index[-1].date()),
        "stocks_beat_bonds_mtd": {
            "n_months": int(len(up)),
            "day_m1_spy_bps": round(float(up["day_m1_spy_pct"].mean() * 100.0), 2),
            "day_m1_spy_win_pct": round(float((up["day_m1_spy_pct"] > 0).mean() * 100.0), 1),
            "day_m1_tlt_bps": round(float(up["day_m1_tlt_pct"].mean() * 100.0), 2),
        },
        "bonds_beat_stocks_mtd": {
            "n_months": int(len(dn)),
            "day_m1_spy_bps": round(float(dn["day_m1_spy_pct"].mean() * 100.0), 2),
            "day_m1_spy_win_pct": round(float((dn["day_m1_spy_pct"] > 0).mean() * 100.0), 1),
            "day_m1_tlt_bps": round(float(dn["day_m1_tlt_pct"].mean() * 100.0), 2),
        },
        "spread_bps": round(float((dn["day_m1_spy_pct"].mean() - up["day_m1_spy_pct"].mean()) * 100.0), 2),
        "t_stat": t_spread,
        "p_value": p_spread,
        "pearson_r": round(r_corr, 4),
        "extreme_abs_mtd_gt_3pct": {
            "stocks_gt_3_n": int(len(big_up)),
            "stocks_gt_3_day_m1_spy_bps": round(float(big_up["day_m1_spy_pct"].mean() * 100.0), 2),
            "bonds_gt_3_n": int(len(big_dn)),
            "bonds_gt_3_day_m1_spy_bps": round(float(big_dn["day_m1_spy_pct"].mean() * 100.0), 2),
            "t_stat": t_big,
            "p_value": p_big,
        },
        "causal_day_m1_switch": switch_sweep,
        "blind_day_m1_2bps": compute_metrics(r_blind),
        "rebalance_switch_series": switch_series,
        "scatter_points": rdf[["ym", "mtd_diff_pct", "day_m1_spy_pct", "day_m1_tlt_pct"]].to_dict(orient="records"),
    }


def run_intraday_tom_fade(
    df_1h: pd.DataFrame,
    exec_lag: int = 1,
    cost_bps: float = 0.0,
) -> tuple[pd.Series, pd.Series]:
    """Strictly causal 1h intraday strategy: Long SPY on Day -1 NY afternoon (14:00-15:00) vs Short Day +1 open."""
    if exec_lag < 1:
        raise ValueError("exec_lag must be >= 1")
    s = df_1h["Close"].dropna()
    ret = s.pct_change().fillna(0.0)
    idx_ny = s.index.tz_convert("America/New_York") if s.index.tz is not None else s.index
    dates = pd.Series(idx_ny.date, index=s.index)
    hours = pd.Series(idx_ny.hour, index=s.index)

    uniq_dates = pd.DataFrame({"date": sorted(dates.unique())})
    uniq_dates["ym"] = pd.to_datetime(uniq_dates["date"]).dt.to_period("M")
    uniq_dates["td_start"] = uniq_dates.groupby("ym").cumcount() + 1
    uniq_dates["td_len"] = uniq_dates.groupby("ym")["date"].transform("count")
    uniq_dates["td_end"] = uniq_dates["td_start"] - uniq_dates["td_len"] - 1

    meta = pd.DataFrame({"date": dates, "hour": hours}, index=s.index).merge(uniq_dates, on="date", how="left")
    meta.index = s.index

    # Calendar hour signal is known monotonically from trading calendar:
    # Signal emitted at bar t for next bar (or delayed by exec_lag)
    # Test: Long TLT on Day -1 final hours (13:00-15:00), Short TLT on Day +1 09:30 hour (after month-end window closes)
    raw_sig = pd.Series(0.0, index=s.index)
    raw_sig[(meta["td_end"] == -1) & (meta["hour"].isin([13, 14]))] = 1.0
    raw_sig[(meta["td_start"] == 1) & (meta["hour"] == 9)] = -1.0

    pos = raw_sig.shift(exec_lag).fillna(0.0)
    turns = pos.diff().abs().fillna(pos.abs())
    r_net = pos * ret - turns * (cost_bps * 1e-4)
    return r_net, pos


def build_bond_and_intraday_module(
    ds: pd.DataFrame,
    di: pd.DataFrame,
    dt: pd.DataFrame,
    spy_1h: pd.DataFrame,
    iwm_1h: pd.DataFrame,
    tlt_1h: pd.DataFrame,
) -> dict[str, Any]:
    """Module 7: TLT Bond Duration Extension Mirror + Overnight/Intraday Split + 1h Microscope (lag-1 vs lag-2)."""
    print("[Module 7] Computing TLT Bond Duration Mirror & Intraday/Overnight Microscope...", flush=True)

    # 1. TLT Relative Day Profile (-5..+5)
    tlt_profile = []
    for k in [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5]:
        sk = dt[dt["td_end"] == k]["ret"] if k < 0 else dt[dt["td_start"] == k]["ret"]
        t, p = ttest_1samp(sk)
        tlt_profile.append(
            {
                "rel_day": k,
                "label": f"D{k:+d}",
                "mean_bps": round(float(sk.mean() * 10000.0), 2),
                "win_rate_pct": round(float((sk > 0).mean() * 100.0), 1),
                "t_stat": t,
                "p_value": p,
            }
        )

    # 2. TLT Long (-2,-1) / Short (+1..+3) Cycle Strategy
    t_pos = pd.Series(0.0, index=dt.index)
    t_pos[dt["td_end"].isin([-2, -1])] = 1.0
    t_pos[dt["td_start"].isin([1, 2, 3])] = -1.0

    tlt_sweep: dict[str, Any] = {}
    r_tlt_2b = None
    for bps in (0, 2, 5, 10):
        rn = apply_position_returns(dt["ret"], t_pos, float(bps))
        act = rn[t_pos != 0.0]
        t_st, p_st = ttest_1samp(act)
        m = compute_metrics(rn)
        m["active_t_stat"] = t_st
        m["active_p_value"] = p_st
        tlt_sweep[f"{bps}bps"] = m
        if bps == 2:
            r_tlt_2b = rn

    tlt_eras = {}
    for k, s_dt, e_dt in [("2002_2012", "2002-01-01", "2012-12-31"), ("2013_2026", "2013-01-01", "2026-12-31")]:
        sub = dt.loc[s_dt:e_dt]
        rn = apply_position_returns(sub["ret"], t_pos.loc[sub.index], 2.0)
        tlt_eras[k] = compute_metrics(rn)

    eq_tlt_strat = INITIAL_CAPITAL * (1.0 + r_tlt_2b).cumprod()
    eq_tlt_bh = INITIAL_CAPITAL * (1.0 + dt["ret"]).cumprod()
    tlt_idx = downsample_indices(len(dt), target_points=220)
    tlt_series = [
        {
            "date": str(dt.index[i].date()),
            "tlt_cycle_2bps": round(float(eq_tlt_strat.iloc[i]), 2),
            "tlt_bh": round(float(eq_tlt_bh.iloc[i]), 2),
        }
        for i in tlt_idx
    ]

    # 3. Overnight vs Intraday Decomposition
    def _on_id_split(df_x: pd.DataFrame) -> list[dict[str, Any]]:
        buckets = [
            ("front_run", "Front-Run (-5..-2)", df_x["td_end"].isin([-5, -4, -3, -2])),
            ("day_m1", "Last Day (-1)", df_x["td_end"] == -1),
            ("day_p1", "First Day (+1)", df_x["td_start"] == 1),
            ("day_p2_p3", "Days +2..+3", df_x["td_start"].isin([2, 3])),
            ("mid_month", "Mid-Month", (df_x["td_end"] < -5) & (df_x["td_start"] > 3)),
        ]
        rows = []
        for b_id, b_lbl, cond in buckets:
            sub = df_x[cond]
            rows.append(
                {
                    "bucket": b_id,
                    "label": b_lbl,
                    "n_days": int(len(sub)),
                    "total_bps": round(float(sub["ret"].mean() * 10000.0), 2),
                    "overnight_bps": round(float(sub["on_ret"].mean() * 10000.0), 2),
                    "intraday_bps": round(float(sub["id_ret"].mean() * 10000.0), 2),
                }
            )
        return rows

    # 4. Hourly Intraday Microscope (730d) + lag-1 vs lag-2 Bounce Check
    hourly_profiles: dict[str, Any] = {}
    for nm, dfh in [("spy_1h", spy_1h), ("iwm_1h", iwm_1h), ("tlt_1h", tlt_1h)]:
        s = dfh["Close"].dropna()
        r = s.pct_change().dropna()
        idx_ny = r.index.tz_convert("America/New_York") if r.index.tz is not None else r.index
        d = pd.DataFrame({"ret": r.values, "date": idx_ny.date, "hour": idx_ny.hour}, index=r.index)
        dts = pd.DataFrame({"date": sorted(d["date"].unique())})
        dts["ym"] = pd.to_datetime(dts["date"]).dt.to_period("M")
        dts["td_start"] = dts.groupby("ym").cumcount() + 1
        dts["td_len"] = dts.groupby("ym")["date"].transform("count")
        dts["td_end"] = dts["td_start"] - dts["td_len"] - 1
        d = d.merge(dts, on="date", how="left")

        d1_hours = []
        p1_hours = []
        for hr in sorted(d["hour"].unique()):
            s_dm1 = d[(d["td_end"] == -1) & (d["hour"] == hr)]["ret"]
            s_dp1 = d[(d["td_start"] == 1) & (d["hour"] == hr)]["ret"]
            d1_hours.append({"hour": int(hr), "count": int(len(s_dm1)), "mean_bps": round(float(s_dm1.mean() * 10000.0), 2) if len(s_dm1) else 0.0})
            p1_hours.append({"hour": int(hr), "count": int(len(s_dp1)), "mean_bps": round(float(s_dp1.mean() * 10000.0), 2) if len(s_dp1) else 0.0})

        hourly_profiles[nm] = {
            "n_bars": int(len(d)),
            "day_m1_by_hour": d1_hours,
            "day_p1_by_hour": p1_hours,
        }

    # Explicit lag-1 vs lag-2 check on TLT 1h Turn-of-Month Short Day +1 opening drop / Long Day -1 close
    tlt_1h_lags = {}
    for lag in (1, 2):
        for bps in (0.0, 2.0):
            r_h, _ = run_intraday_tom_fade(tlt_1h, exec_lag=lag, cost_bps=bps)
            # 7 trading hours per US equity day (~1764 bars/yr)
            tlt_1h_lags[f"lag{lag}_{int(bps)}bps"] = compute_metrics(r_h, periods_per_year=252.0 * 7.0)

    return {
        "tlt_2002_2026": {
            "start": str(dt.index[0].date()),
            "end": str(dt.index[-1].date()),
            "relative_day_profile": tlt_profile,
            "buy_and_hold": compute_metrics(dt["ret"]),
            "cycle_strategy_sweep": tlt_sweep,
            "cycle_eras_2bps": tlt_eras,
            "tlt_cycle_series": tlt_series,
        },
        "overnight_vs_intraday": {
            "spy_1993_2026": _on_id_split(ds),
            "spy_2013_2026": _on_id_split(ds.loc["2013-01-01":]),
            "iwm_2000_2026": _on_id_split(di),
        },
        "intraday_1h_microscope": {
            "profiles": hourly_profiles,
            "tlt_1h_lag_bounce_check": tlt_1h_lags,
        },
    }


def build_alternative_candidates_probe(dg: pd.DataFrame) -> dict[str, Any]:
    """Store concise verified benchmarks for Topic Matrix candidates #2 (Sell in May) & #3 (Golden Cross)."""
    print("[Module 8] Recording verified Topic Matrix comparison probes (Sell in May & Golden Cross)...", flush=True)
    s = dg["Close"]
    ret = dg["ret"]

    # Candidate #2: Sell in May (Nov-Apr vs May-Oct)
    nov_apr = ret.index.month.isin([11, 12, 1, 2, 3, 4])
    sim_eras = {}
    for y1, y2 in [(1950, 1979), (1980, 1999), (2000, 2012), (2013, 2026)]:
        sub = ret.loc[f"{y1}-01-01":f"{y2}-12-31"]
        m = sub.index.month.isin([11, 12, 1, 2, 3, 4])
        yrs = (sub.index[-1] - sub.index[0]).days / 365.25
        c_na = ((1.0 + sub.where(m, 0.0)).prod() ** (1.0 / yrs) - 1.0) * 100.0
        c_mo = ((1.0 + sub.where(~m, 0.0)).prod() ** (1.0 / yrs) - 1.0) * 100.0
        sim_eras[f"{y1}_{y2}"] = {
            "nov_apr_cagr_pct": round(float(c_na), 2),
            "may_oct_cagr_pct": round(float(c_mo), 2),
            "spread_pct": round(float(c_na - c_mo), 2),
        }

    # Candidate #3: Golden Cross (50 > 200 SMA)
    sma50 = s.rolling(50).mean()
    sma200 = s.rolling(200).mean()
    sig_gc = (sma50 > sma200).shift(1).reindex(ret.index)
    sig_gc = sig_gc.where(sig_gc.notna(), False).astype(bool)
    gc_full = compute_metrics(ret.where(sig_gc, 0.0))
    gc_2010 = compute_metrics(ret.loc["2010-01-01":].where(sig_gc.loc["2010-01-01":], 0.0))
    bh_2010 = compute_metrics(ret.loc["2010-01-01":])

    return {
        "sell_in_may_1950_2026": {
            "nov_apr_full": compute_metrics(ret.where(nov_apr, 0.0)),
            "may_oct_full": compute_metrics(ret.where(~nov_apr, 0.0)),
            "eras": sim_eras,
        },
        "golden_cross_1950_2026": {
            "gc_full": gc_full,
            "gc_2010_2026": gc_2010,
            "bh_2010_2026": bh_2010,
        },
    }


def run_all() -> dict[str, Any]:
    """Run all Episode 16 backtests and write results.json."""
    sp500_df = load_ohlc(DAILY_DIR / "sp500.csv")
    irx_df = load_ohlc(DAILY_DIR / "irx.csv")
    spy_df = load_ohlc(DAILY_DIR / "spy.csv")
    rut_df = load_ohlc(DAILY_DIR / "rut.csv")
    iwm_df = load_ohlc(DAILY_DIR / "iwm.csv")
    nikkei_df = load_ohlc(DAILY_DIR / "nikkei.csv")
    dax_df = load_ohlc(DAILY_DIR / "dax.csv")
    ftse_df = load_ohlc(DAILY_DIR / "ftse.csv")
    tlt_df = load_ohlc(DAILY_DIR / "tlt.csv")
    btc_df = load_ohlc(DAILY_DIR / "btc.csv")

    spy_1h = load_ohlc(INTRADAY_DIR / "spy_1h.csv")
    iwm_1h = load_ohlc(INTRADAY_DIR / "iwm_1h.csv")
    tlt_1h = load_ohlc(INTRADAY_DIR / "tlt_1h.csv")

    dg = tag_month_days(sp500_df)
    ds = tag_month_days(spy_df)
    dr = tag_month_days(rut_df)
    di = tag_month_days(iwm_df)
    dn = tag_month_days(nikkei_df)
    ddax = tag_month_days(dax_df)
    df_uk = tag_month_days(ftse_df)
    dt = tag_month_days(tlt_df)
    dbtc = tag_month_days(btc_df)

    mod1 = build_sp500_77y_module(dg)
    mod2 = build_spy_total_return_module(ds, dg, irx_df)
    mod3 = build_heatmap_module(dg)
    mod4 = build_micro_windows(dg, ds, dt)
    mod5 = build_global_migration_module(dg, dr, di, dn, ddax, df_uk, dbtc)
    mod6 = build_pension_rebalance_module(ds, dt)
    mod7 = build_bond_and_intraday_module(ds, di, dt, spy_1h, iwm_1h, tlt_1h)
    mod8 = build_alternative_candidates_probe(dg)

    results: dict[str, Any] = {
        "episode": "ep16-turn-of-the-month",
        "data_source": "Yahoo Finance real historical daily & 1h data (auto_adjust=True)",
        "sp500_77y": {
            "metadata": mod1["metadata"],
            "eras": mod1["eras"],
        },
        "sp500_77y_series": mod1["sp500_77y_series"],
        "era3_2006_2026_series": mod1["era3_2006_2026_series"],
        "rolling_sharpe_series": mod1["rolling_sharpe_series"],
        "spy_total_return_33y": mod2,
        "decade_day_heatmap": mod3,
        "micro_trade_1987": mod4["micro_trade_1987"],
        "micro_trade_1987_summary": mod4["micro_trade_1987_summary"],
        "micro_trade_2024": mod4["micro_trade_2024"],
        "global_migration": {
            "markets": mod5["markets"],
            "iwm_2000_2026_summary": mod5["iwm_2000_2026_summary"],
        },
        "iwm_duel_series": mod5["iwm_duel_series"],
        "pension_rebalance_60_40": {k: v for k, v in mod6.items() if k != "rebalance_switch_series"},
        "rebalance_switch_series": mod6["rebalance_switch_series"],
        "bond_mirror_and_intraday": {
            "tlt_2002_2026": {k: v for k, v in mod7["tlt_2002_2026"].items() if k != "tlt_cycle_series"},
            "overnight_vs_intraday": mod7["overnight_vs_intraday"],
            "intraday_1h_microscope": mod7["intraday_1h_microscope"],
        },
        "tlt_cycle_series": mod7["tlt_2002_2026"]["tlt_cycle_series"],
        "alternative_candidates_probe": mod8,
    }

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB)", flush=True)
    return results


def print_summary(res: dict[str, Any]) -> None:
    """Print clean console audit summary of key empirical metrics."""
    print("\n" + "=" * 84)
    print("EPISODE 16 EMPIRICAL AUDIT SUMMARY (TURN-OF-THE-MONTH EFFECT)")
    print("=" * 84)
    for k in ("era1_1950_1987", "era2_1988_2005", "era3_2006_2026", "full_1950_2026"):
        e = res["sp500_77y"]["eras"][k]
        t4 = e["strategies"]["classic_tom4"]
        fr = e["strategies"]["front_run"]
        print(
            f"  {e['label']:36s} | TOM4 Share: {t4['share_of_log_return_pct']:5.1f}% | "
            f"TOM4 10v: {t4['vol10_0bps']['cagr_pct']:+5.2f}% (Sh {t4['vol10_0bps']['sharpe_ratio']:.2f}, t={t4['t_stat_vs_zero']:+.2f}) | "
            f"FR 10v: {fr['vol10_0bps']['cagr_pct']:+5.2f}% (Sh {fr['vol10_0bps']['sharpe_ratio']:.2f}, t={fr['t_stat_vs_zero']:+.2f})"
        )

    reb = res["pension_rebalance_60_40"]
    print(
        f"\n  60/40 Causal Rebalance (n={reb['n_months']}): "
        f"Stocks>Bonds Day-1 SPY = {reb['stocks_beat_bonds_mtd']['day_m1_spy_bps']:+.1f}bp | "
        f"Bonds>Stocks Day-1 SPY = {reb['bonds_beat_stocks_mtd']['day_m1_spy_bps']:+.1f}bp | "
        f"Spread = {reb['spread_bps']:+.1f}bp (t={reb['t_stat']:+.2f}, p={reb['p_value']:.4f})"
    )
    sw2 = reb["causal_day_m1_switch"]["2bps"]
    print(
        f"  Causal Day-1 Switch @2bps: Total={sw2['total_return_pct']:+.1f}%, "
        f"Sharpe={sw2['sharpe_ratio']:+.3f}, WinRate={sw2['win_rate_pct']}%, t={sw2['t_stat']:+.2f}"
    )

    tlt = res["bond_mirror_and_intraday"]["tlt_2002_2026"]
    print(
        f"\n  TLT Bond Cycle @2bps: Total={tlt['cycle_strategy_sweep']['2bps']['total_return_pct']:+.1f}%, "
        f"CAGR={tlt['cycle_strategy_sweep']['2bps']['cagr_pct']:+.2f}%, "
        f"Sharpe={tlt['cycle_strategy_sweep']['2bps']['sharpe_ratio']:+.3f} "
        f"(2002-12 Sh {tlt['cycle_eras_2bps']['2002_2012']['sharpe_ratio']:.2f} -> "
        f"2013-26 Sh {tlt['cycle_eras_2bps']['2013_2026']['sharpe_ratio']:.2f})"
    )
    print(
        f"  Micro Windows: 1987 Net={res['micro_trade_1987_summary']['net_return_pct']:+.2f}% | "
        f"2024 Jan 31 Day-1 SPY={res['micro_trade_2024']['rebalance_day_spy_ret_pct']:+.2f}%, "
        f"TLT={res['micro_trade_2024']['rebalance_day_tlt_ret_pct']:+.2f}%"
    )
    print("=" * 84)


if __name__ == "__main__":
    results = run_all()
    print_summary(results)

"""Backtest Statistical Arbitrage (KO vs PEP, 1 vs 6-Peer Basket, 7-Stock Basket, and Intraday) on Yahoo Finance data."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

EP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = EP_DIR / "data"
OUT_JSON = DATA_DIR / "results.json"

INITIAL_CAPITAL = 10_000.0
TRADING_DAYS_PER_YEAR = 252
SHORT_BORROW_ANNUAL = 0.005  # 0.50% annual borrow fee on short leg

TICKERS = ["KO", "PEP", "PG", "CL", "KMB", "GIS", "HSY"]


def compute_metrics(returns: pd.Series, periods_per_year: float = TRADING_DAYS_PER_YEAR) -> dict:
    """Compute CAGR, Sharpe, Max Drawdown, Volatility, Final Equity, Win Rate."""
    r = returns.dropna()
    n = len(r)
    if n < 2:
        return {}
    equity = INITIAL_CAPITAL * (1.0 + r).cumprod()
    final_eq = float(equity.iloc[-1])
    total_ret_pct = (final_eq / INITIAL_CAPITAL - 1.0) * 100.0
    years = n / periods_per_year
    cagr_pct = ((final_eq / INITIAL_CAPITAL) ** (1.0 / years) - 1.0) * 100.0 if final_eq > 0 and years > 0 else -100.0
    std = float(r.std(ddof=1))
    ann_vol_pct = std * np.sqrt(periods_per_year) * 100.0
    sharpe = float((r.mean() / std) * np.sqrt(periods_per_year)) if std > 0 else 0.0
    drawdown = (equity / equity.cummax()) - 1.0
    max_dd_pct = float(drawdown.min() * 100.0)
    active_r = r[r != 0]
    win_rate_pct = float((active_r > 0).mean() * 100.0) if len(active_r) > 0 else 0.0

    return {
        "n_bars": int(n),
        "years": round(years, 2),
        "final_equity": round(final_eq, 2),
        "total_return_pct": round(total_ret_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "ann_vol_pct": round(ann_vol_pct, 2),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "win_rate_pct": round(win_rate_pct, 2),
    }


def downsample_indices(n: int, target_points: int = 220, include_indices: list[int] | None = None) -> list[int]:
    if n <= target_points:
        return list(range(n))
    idx = np.linspace(0, n - 1, target_points, dtype=int).tolist()
    idx.append(n - 1)
    if include_indices:
        for extra in include_indices:
            if 0 <= extra < n:
                idx.append(int(extra))
    return sorted(set(idx))


def run_causal_zscore_positions(z: pd.Series, entry_z: float, exit_z: float) -> pd.Series:
    """Strictly causal state machine: z[t-1] determines position held during t."""
    zv = z.values
    pos = np.zeros(len(zv), dtype=float)
    cur = 0.0
    for i in range(1, len(zv)):
        z_prev = zv[i - 1]
        if np.isnan(z_prev):
            pos[i] = 0.0
            cur = 0.0
            continue
        if cur == 0.0:
            if z_prev > entry_z:
                cur = -1.0  # short asset 1, long asset 2
            elif z_prev < -entry_z:
                cur = 1.0   # long asset 1, short asset 2
        elif cur == 1.0 and z_prev >= -exit_z:
            cur = 0.0
        elif cur == -1.0 and z_prev <= exit_z:
            cur = 0.0
        pos[i] = cur
    return pd.Series(pos, index=z.index)


def run_ko_pep_log_ratio(
    s1: pd.Series,
    s2: pd.Series,
    lookback: int = 60,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    cost_bps: float = 0.0,
    borrow_ann: float = 0.0,
    periods_per_year: float = TRADING_DAYS_PER_YEAR,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    spread = np.log(s1 / s2)
    z = (spread - spread.rolling(lookback).mean()) / spread.rolling(lookback).std()
    pos = run_causal_zscore_positions(z, entry_z, exit_z)
    r1 = s1.pct_change().fillna(0.0)
    r2 = s2.pct_change().fillna(0.0)
    gross = pos * 0.5 * (r1 - r2)
    tc = pos.diff().abs().fillna(0.0) * (cost_bps * 1e-4)
    borrow = (pos.abs() * 0.5) * (borrow_ann / periods_per_year)
    net = gross - tc - borrow
    return net, pos, z


def run_ko_pep_ols_beta(
    s1: pd.Series,
    s2: pd.Series,
    lookback: int = 60,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    cost_bps: float = 0.0,
    borrow_ann: float = 0.0,
) -> pd.Series:
    """Strictly causal rolling OLS beta pairs strategy with beta-weighted hedged legs."""
    lp1, lp2 = np.log(s1), np.log(s2)
    cov = lp1.rolling(lookback).cov(lp2)
    var = lp2.rolling(lookback).var()
    beta = (cov / var).clip(0.2, 5.0)
    spread = lp1 - beta * lp2
    mu = spread.rolling(lookback).mean()
    sd = spread.rolling(lookback).std()
    z = (spread - mu) / sd
    pos = run_causal_zscore_positions(z, entry_z, exit_z)
    beta_prev = beta.shift(1).fillna(1.0)
    w1 = 1.0 / (1.0 + beta_prev)
    w2 = beta_prev / (1.0 + beta_prev)
    r1 = s1.pct_change().fillna(0.0)
    r2 = s2.pct_change().fillna(0.0)
    gross = pos * (w1 * r1 - w2 * r2)
    tc = pos.diff().abs().fillna(0.0) * (cost_bps * 1e-4)
    borrow = (pos.abs() * 0.5) * (borrow_ann / TRADING_DAYS_PER_YEAR)
    return gross - tc - borrow


def run_ko_pep_stoploss(
    s1: pd.Series,
    s2: pd.Series,
    lookback: int = 60,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    stop_z: float = 3.5,
    cost_bps: float = 2.0,
    borrow_ann: float = SHORT_BORROW_ANNUAL,
    periods_per_year: float = TRADING_DAYS_PER_YEAR,
) -> tuple[pd.Series, pd.Series]:
    """Strictly causal Z-score pairs strategy with hard stop-loss at |z| > stop_z."""
    spread = np.log(s1 / s2)
    z = (spread - spread.rolling(lookback).mean()) / spread.rolling(lookback).std()
    zv = z.values
    pos_arr = np.zeros(len(zv), dtype=float)
    cur = 0.0
    stopped = False
    for i in range(1, len(zv)):
        zp = zv[i - 1]
        if np.isnan(zp):
            cur = 0.0
            stopped = False
            pos_arr[i] = 0.0
            continue
        if stopped:
            if abs(zp) <= exit_z:
                stopped = False
            pos_arr[i] = 0.0
            continue
        if cur == 0.0:
            if entry_z < zp <= stop_z:
                cur = -1.0
            elif -stop_z <= zp < -entry_z:
                cur = 1.0
        elif cur == 1.0:
            if zp >= -exit_z:
                cur = 0.0
            elif zp < -stop_z:
                cur = 0.0
                stopped = True
        elif cur == -1.0:
            if zp <= exit_z:
                cur = 0.0
            elif zp > stop_z:
                cur = 0.0
                stopped = True
        pos_arr[i] = cur
    pos = pd.Series(pos_arr, index=z.index)
    r1 = s1.pct_change().fillna(0.0)
    r2 = s2.pct_change().fillna(0.0)
    gross = pos * 0.5 * (r1 - r2)
    tc = pos.diff().abs().fillna(0.0) * (cost_bps * 1e-4)
    borrow = (pos.abs() * 0.5) * (borrow_ann / periods_per_year)
    return gross - tc - borrow, pos


def run_single_vs_basket(
    df: pd.DataFrame,
    target: str,
    lookback: int = 60,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    cost_bps: float = 2.0,
    borrow_ann: float = SHORT_BORROW_ANNUAL,
    periods_per_year: float = TRADING_DAYS_PER_YEAR,
) -> tuple[pd.Series, pd.Series]:
    """Trade one target stock against an equal-weight log-basket of its N-1 peers."""
    lp = np.log(df)
    rets = df.pct_change().fillna(0.0)
    others = [c for c in df.columns if c != target]
    spread = lp[target] - lp[others].mean(axis=1)
    z = (spread - spread.rolling(lookback).mean()) / spread.rolling(lookback).std()
    pos = run_causal_zscore_positions(z, entry_z, exit_z)
    gross = pos * 0.5 * (rets[target] - rets[others].mean(axis=1))
    tc = pos.diff().abs().fillna(0.0) * (cost_bps * 1e-4)
    borrow = (pos.abs() * 0.5) * (borrow_ann / periods_per_year)
    return gross - tc - borrow, pos


def run_basket_statarb(
    df: pd.DataFrame,
    lookback: int = 20,
    entry_z: float = 1.5,
    exit_z: float = 0.25,
    cost_bps: float = 0.0,
    borrow_ann: float = 0.0,
    periods_per_year: float = TRADING_DAYS_PER_YEAR,
    exec_lag: int = 1,
) -> tuple[pd.Series, float]:
    """Trade equal-weight portfolio of every stock vs its N-1 peer basket."""
    lp = np.log(df)
    rets = df.pct_change().fillna(0.0)
    strat_rets = []
    total_round_trips = 0.0
    for col in df.columns:
        others = [c for c in df.columns if c != col]
        basket_lp = lp[others].mean(axis=1)
        basket_ret = rets[others].mean(axis=1)
        spread = lp[col] - basket_lp
        z = (spread - spread.rolling(lookback).mean()) / spread.rolling(lookback).std()
        pos = run_causal_zscore_positions(z, entry_z, exit_z)
        if exec_lag >= 2:
            pos = pos.shift(exec_lag - 1).fillna(0.0)
        total_round_trips += float(pos.diff().abs().sum() / 2.0)
        gross = pos * 0.5 * (rets[col] - basket_ret)
        tc = pos.diff().abs().fillna(0.0) * (cost_bps * 1e-4)
        borrow = (pos.abs() * 0.5) * (borrow_ann / periods_per_year)
        strat_rets.append(gross - tc - borrow)
    port = pd.concat(strat_rets, axis=1).mean(axis=1)
    avg_trades = total_round_trips / len(df.columns)
    return port, avg_trades


def estimate_ou_halflife(spread: pd.Series) -> float:
    s = spread.dropna()
    ds = s.diff().dropna()
    s_lag = s.shift(1).dropna().reindex(ds.index)
    slope = float(np.polyfit(s_lag.values, ds.values, 1)[0])
    if slope >= 0:
        return float("inf")
    return float(-np.log(2.0) / slope)


def compute_dickey_fuller_tstat(spread: pd.Series) -> float:
    s = spread.dropna()
    ds = s.diff().dropna()
    s_lag = s.shift(1).dropna().reindex(ds.index)
    X = np.column_stack([np.ones(len(s_lag)), s_lag.values])
    beta = np.linalg.lstsq(X, ds.values, rcond=None)[0]
    resid = ds.values - X @ beta
    s2 = float(np.sum(resid ** 2) / max(1, len(s_lag) - 2))
    cov = s2 * np.linalg.inv(X.T @ X)
    se = float(np.sqrt(cov[1, 1]))
    return float(beta[1] / se) if se > 0 else 0.0


def compute_drawdown_anatomy(rets: pd.Series) -> dict:
    r = rets.dropna()
    eq = INITIAL_CAPITAL * (1.0 + r).cumprod()
    peak = eq.cummax()
    dd = eq / peak - 1.0
    trough_dt = dd.idxmin()
    max_dd_pct = float(dd.min() * 100.0)
    peak_dt = eq.loc[:trough_dt].idxmax()
    after = eq.loc[trough_dt:]
    rec = after[after >= eq.loc[peak_dt]]
    rec_dt = rec.index[0].strftime("%Y-%m-%d") if len(rec) > 0 else "NEVER"

    uw = dd < 0
    uw_days = int(uw.groupby((~uw).cumsum()).cumsum().max())
    longest_uw_years = round(uw_days / TRADING_DAYS_PER_YEAR, 1)

    ann_vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    lev = (0.10 / ann_vol) if ann_vol > 0 else 1.0
    eq_vt = INITIAL_CAPITAL * (1.0 + r * lev).cumprod()
    dd_vt = float(((eq_vt / eq_vt.cummax()) - 1.0).min() * 100.0)

    ann_rets = (1.0 + r).resample("YE").prod() - 1.0
    worst_yr = int(ann_rets.idxmin().year)
    worst_yr_pct = round(float(ann_rets.min() * 100.0), 2)

    return {
        "max_dd_pct": round(max_dd_pct, 2),
        "peak_date": peak_dt.strftime("%Y-%m-%d"),
        "peak_equity": round(float(eq.loc[peak_dt]), 2),
        "trough_date": trough_dt.strftime("%Y-%m-%d"),
        "trough_equity": round(float(eq.loc[trough_dt]), 2),
        "recovery_date": rec_dt,
        "longest_underwater_years": longest_uw_years,
        "vol_10pct_leverage": round(lev, 2),
        "vol_10pct_max_dd_pct": round(dd_vt, 2),
        "worst_year": worst_yr,
        "worst_year_pct": worst_yr_pct,
    }


def extract_worst_trades(rets: pd.Series, pos: pd.Series, top_n: int = 3) -> list[dict]:
    trades = []
    in_t = False
    st = None
    for d in rets.index:
        p = float(pos.loc[d])
        if p != 0.0 and not in_t:
            in_t = True
            st = d
        elif p == 0.0 and in_t and st is not None:
            tr = float((1.0 + rets.loc[st:d]).prod() - 1.0)
            trades.append({
                "entry_date": st.strftime("%Y-%m-%d"),
                "exit_date": d.strftime("%Y-%m-%d"),
                "days": int((d - st).days),
                "direction": "LONG KO / SHORT PEP" if pos.loc[st] > 0 else "SHORT KO / LONG PEP",
                "return_pct": round(tr * 100.0, 2),
            })
            in_t = False
    trades.sort(key=lambda x: x["return_pct"])
    return trades[:top_n]


def main() -> None:
    daily_csv = DATA_DIR / "staples_daily.csv"
    if not daily_csv.exists():
        raise FileNotFoundError(f"Missing {daily_csv}. Run fetch_data.py first.")

    df_full = pd.read_csv(daily_csv, parse_dates=["Date"], index_col="Date").sort_index()

    # Run full strategies on entire series so rolling windows warm up in 1980, then slice 1981-01-01 onwards
    kp_0_full, kp_pos_full, kp_z_full = run_ko_pep_log_ratio(df_full["KO"], df_full["PEP"], 60, 2.0, 0.5, 0.0, 0.0)
    kp_2_full, _, _ = run_ko_pep_log_ratio(df_full["KO"], df_full["PEP"], 60, 2.0, 0.5, 2.0, SHORT_BORROW_ANNUAL)
    kp_5_full, _, _ = run_ko_pep_log_ratio(df_full["KO"], df_full["PEP"], 60, 2.0, 0.5, 5.0, SHORT_BORROW_ANNUAL)
    kp_20_2_full, _, _ = run_ko_pep_log_ratio(df_full["KO"], df_full["PEP"], 20, 1.5, 0.25, 2.0, SHORT_BORROW_ANNUAL)
    kp_sl35_2_full, _ = run_ko_pep_stoploss(df_full["KO"], df_full["PEP"], 60, 2.0, 0.5, 3.5, 2.0, SHORT_BORROW_ANNUAL)

    kp_ols_0_full = run_ko_pep_ols_beta(df_full["KO"], df_full["PEP"], 60, 2.0, 0.5, 0.0, 0.0)
    kp_ols_2_full = run_ko_pep_ols_beta(df_full["KO"], df_full["PEP"], 60, 2.0, 0.5, 2.0, SHORT_BORROW_ANNUAL)

    ko_bk60_2_full, _ = run_single_vs_basket(df_full, "KO", 60, 2.0, 0.5, 2.0, SHORT_BORROW_ANNUAL)
    ko_bk20_2_full, _ = run_single_vs_basket(df_full, "KO", 20, 1.5, 0.25, 2.0, SHORT_BORROW_ANNUAL)

    bk_0_full, bk_trades_full = run_basket_statarb(df_full, 20, 1.5, 0.25, 0.0, 0.0)
    bk_2_full, _ = run_basket_statarb(df_full, 20, 1.5, 0.25, 2.0, SHORT_BORROW_ANNUAL)
    bk_5_full, _ = run_basket_statarb(df_full, 20, 1.5, 0.25, 5.0, SHORT_BORROW_ANNUAL)

    bk_60_0_full, _ = run_basket_statarb(df_full, 60, 2.0, 0.5, 0.0, 0.0)
    bk_60_2_full, _ = run_basket_statarb(df_full, 60, 2.0, 0.5, 2.0, SHORT_BORROW_ANNUAL)

    eval_start = "1981-01-01"
    df = df_full.loc[eval_start:].copy()
    series_map = {
        "ko_pep_0bps": kp_0_full.loc[eval_start:],
        "ko_pep_2bps": kp_2_full.loc[eval_start:],
        "ko_pep_5bps": kp_5_full.loc[eval_start:],
        "ko_pep_20_2bps": kp_20_2_full.loc[eval_start:],
        "ko_pep_sl35_2bps": kp_sl35_2_full.loc[eval_start:],
        "ko_pep_ols_0bps": kp_ols_0_full.loc[eval_start:],
        "ko_pep_ols_2bps": kp_ols_2_full.loc[eval_start:],
        "ko_vs_basket_60_2bps": ko_bk60_2_full.loc[eval_start:],
        "ko_vs_basket_20_2bps": ko_bk20_2_full.loc[eval_start:],
        "basket_0bps": bk_0_full.loc[eval_start:],
        "basket_2bps": bk_2_full.loc[eval_start:],
        "basket_5bps": bk_5_full.loc[eval_start:],
        "basket_60_0bps": bk_60_0_full.loc[eval_start:],
        "basket_60_2bps": bk_60_2_full.loc[eval_start:],
    }

    overall_metrics = {k: compute_metrics(s) for k, s in series_map.items()}

    eras_spec = [
        ("1981-2002 (Golden Era: Pre-Publication)", "1981-01-01", "2002-12-31"),
        ("2003-2014 (Post-Paper & Quant Quake)", "2003-01-01", "2014-12-31"),
        ("2015-2026 (Structural Drift & HFT Era)", "2015-01-01", "2026-12-31"),
    ]
    era_metrics: dict[str, dict] = {}
    cointegration_by_era: dict[str, dict] = {}
    for label, st, en in eras_spec:
        era_metrics[label] = {k: compute_metrics(s.loc[st:en]) for k, s in series_map.items()}
        sub_df = df.loc[st:en]
        r_corr = float(sub_df["KO"].pct_change().corr(sub_df["PEP"].pct_change()))
        sp = np.log(sub_df["KO"] / sub_df["PEP"])
        hl = estimate_ou_halflife(sp)
        df_t = compute_dickey_fuller_tstat(sp)
        cointegration_by_era[label] = {
            "daily_return_corr": round(r_corr, 3),
            "ou_halflife_days": round(hl, 1) if np.isfinite(hl) else None,
            "df_tstat": round(df_t, 2),
        }

    # Single-stock vs 6-peer basket across all 7 tickers (20, 1.5, 0.25, 2 bps)
    single_vs_basket_summary: dict[str, dict] = {}
    for ticker in TICKERS:
        s_ret, _ = run_single_vs_basket(df_full, ticker, 20, 1.5, 0.25, 2.0, SHORT_BORROW_ANNUAL)
        s_eval = s_ret.loc[eval_start:]
        m_full = compute_metrics(s_eval)
        m_era3 = compute_metrics(s_eval.loc["2015-01-01":"2026-12-31"])
        single_vs_basket_summary[ticker] = {
            "full": {
                "cagr_pct": m_full["cagr_pct"],
                "sharpe_ratio": m_full["sharpe_ratio"],
                "max_drawdown_pct": m_full["max_drawdown_pct"],
            },
            "era3_2015_2026": {
                "cagr_pct": m_era3["cagr_pct"],
                "sharpe_ratio": m_era3["sharpe_ratio"],
                "max_drawdown_pct": m_era3["max_drawdown_pct"],
            },
        }

    # Equity curves & drawdown from 1981-01-01
    equities = pd.DataFrame({k: INITIAL_CAPITAL * (1.0 + s).cumprod() for k, s in series_map.items()})
    kp2_dd = ((equities["ko_pep_2bps"] / equities["ko_pep_2bps"].cummax()) - 1.0) * 100.0
    ratio_series = df["KO"] / df["PEP"]

    # Ensure exact 2016 peak and 2026-10-15 trough are included in downsampled indices
    trough_pos = int(kp2_dd.values.argmin())
    peak_pos = int(equities["ko_pep_2bps"].iloc[: trough_pos + 1].values.argmax())
    sample_idx = downsample_indices(len(df), 220, include_indices=[peak_pos, trough_pos])

    ko_pep_equity_series = []
    basket_equity_series = []
    for i in sample_idx:
        dt = df.index[i].strftime("%Y-%m-%d")
        ko_pep_equity_series.append({
            "date": dt,
            "ideal_0bps": round(float(equities["ko_pep_0bps"].iloc[i]), 2),
            "fee_2bps": round(float(equities["ko_pep_2bps"].iloc[i]), 2),
            "fee_5bps": round(float(equities["ko_pep_5bps"].iloc[i]), 2),
            "dd_2bps_pct": round(float(kp2_dd.iloc[i]), 2),
            "ratio": round(float(ratio_series.iloc[i]), 4),
            "ko_price": round(float(df["KO"].iloc[i]), 2),
            "pep_price": round(float(df["PEP"].iloc[i]), 2),
        })
        basket_equity_series.append({
            "date": dt,
            "ideal_0bps": round(float(equities["basket_0bps"].iloc[i]), 2),
            "fee_2bps": round(float(equities["basket_2bps"].iloc[i]), 2),
            "fee_5bps": round(float(equities["basket_5bps"].iloc[i]), 2),
            "ko_pep_0bps": round(float(equities["ko_pep_0bps"].iloc[i]), 2),
            "ko_vs_basket_60_2bps": round(float(equities["ko_vs_basket_60_2bps"].iloc[i]), 2),
            "basket_60_2bps": round(float(equities["basket_60_2bps"].iloc[i]), 2),
        })

    # Drawdown anatomy & regime impact
    drawdown_anatomy = {
        "ko_pep_2bps": compute_drawdown_anatomy(series_map["ko_pep_2bps"]),
        "ko_vs_basket_60_2bps": compute_drawdown_anatomy(series_map["ko_vs_basket_60_2bps"]),
        "basket_60_2bps": compute_drawdown_anatomy(series_map["basket_60_2bps"]),
        "basket_2bps": compute_drawdown_anatomy(series_map["basket_2bps"]),
        "ko_pep_2bps_worst_trades": extract_worst_trades(series_map["ko_pep_2bps"], kp_pos_full.loc[eval_start:], 3),
        "gfc_2008_ko_pep_pct": round(float(((1.0 + series_map["ko_pep_2bps"].loc["2008-01-01":"2009-03-31"]).prod() - 1.0) * 100.0), 2),
        "surge_2025_2026_ko_pep_pct": round(float(((1.0 + series_map["ko_pep_2bps"].loc["2025-01-01":]).prod() - 1.0) * 100.0), 2),
    }

    # Rolling 3-Year (756 trading days) Sharpe Ratio
    rs_win = 756
    rs_df = pd.DataFrame(index=df.index)
    for k in ["ko_pep_0bps", "ko_pep_2bps", "basket_0bps", "basket_2bps"]:
        r = series_map[k]
        rs_df[k] = (r.rolling(rs_win).mean() / r.rolling(rs_win).std(ddof=1)) * np.sqrt(TRADING_DAYS_PER_YEAR)
    valid_rs = rs_df.dropna()
    rs_idx = downsample_indices(len(valid_rs), 200)
    rolling_sharpe_series = []
    for i in rs_idx:
        rolling_sharpe_series.append({
            "date": valid_rs.index[i].strftime("%Y-%m-%d"),
            "ko_pep_0bps": round(float(valid_rs["ko_pep_0bps"].iloc[i]), 3),
            "ko_pep_2bps": round(float(valid_rs["ko_pep_2bps"].iloc[i]), 3),
            "basket_0bps": round(float(valid_rs["basket_0bps"].iloc[i]), 3),
            "basket_2bps": round(float(valid_rs["basket_2bps"].iloc[i]), 3),
        })

    # Clean Single-Trade Micro Window (1998-09-03 to 1998-12-01, 62 trading days, 1 full round-trip Sep 23 -> Oct 15)
    micro_slice = df.loc["1998-09-03":"1998-12-01"]
    m_z = kp_z_full.loc[micro_slice.index]
    m_pos = kp_pos_full.loc[micro_slice.index]
    m_eq0 = (1.0 + kp_0_full.loc[micro_slice.index]).cumprod() - 1.0
    m_eq2 = (1.0 + kp_2_full.loc[micro_slice.index]).cumprod() - 1.0
    micro_trade_1998 = []
    for idx in micro_slice.index:
        micro_trade_1998.append({
            "date": idx.strftime("%Y-%m-%d"),
            "ko": round(float(micro_slice.loc[idx, "KO"]), 3),
            "pep": round(float(micro_slice.loc[idx, "PEP"]), 3),
            "ratio": round(float(micro_slice.loc[idx, "KO"] / micro_slice.loc[idx, "PEP"]), 4),
            "z": round(float(m_z.loc[idx]), 3),
            "pos": int(m_pos.loc[idx]),
            "cum_pnl_0bps": round(float(m_eq0.loc[idx] * 100.0), 3),
            "cum_pnl_2bps": round(float(m_eq2.loc[idx] * 100.0), 3),
        })

    # Ratio historical milestones
    ratio_milestones = {
        "min_ratio": round(float(ratio_series.min()), 3),
        "min_date": ratio_series.idxmin().strftime("%Y-%m-%d"),
        "max_ratio": round(float(ratio_series.max()), 3),
        "max_date": ratio_series.idxmax().strftime("%Y-%m-%d"),
        "mean_1985": round(float(ratio_series.loc["1985-01-01":"1985-12-31"].mean()), 3),
        "mean_1998": round(float(ratio_series.loc["1998-01-01":"1998-12-31"].mean()), 3),
        "mean_2005": round(float(ratio_series.loc["2005-01-01":"2005-12-31"].mean()), 3),
        "mean_2015": round(float(ratio_series.loc["2015-01-01":"2015-12-31"].mean()), 3),
        "mean_2020": round(float(ratio_series.loc["2020-01-01":"2020-12-31"].mean()), 3),
        "mean_2023": round(float(ratio_series.loc["2023-01-01":"2023-12-31"].mean()), 3),
        "mean_2026": round(float(ratio_series.loc["2026-01-01":"2026-12-31"].mean()), 3),
        "end_2026": round(float(ratio_series.iloc[-1]), 3),
    }

    # Intraday Microscope: 1m, 5m, 1h (including lag-2 execution delay test for bid-ask bounce)
    intraday_specs = [
        ("1m", DATA_DIR / "staples_1m.csv", 252 * 390),
        ("5m", DATA_DIR / "staples_5m.csv", 252 * 78),
        ("1h", DATA_DIR / "staples_1h.csv", 252 * 7),
    ]
    intraday_summary: dict[str, dict] = {}
    intraday_1m_series: list[dict] = []
    intraday_5m_series: list[dict] = []

    for interval, csv_p, ann_bars in intraday_specs:
        idf = pd.read_csv(csv_p, parse_dates=["Date"], index_col="Date").sort_index()
        lp_kp = np.log(idf["KO"] / idf["PEP"])
        hl = estimate_ou_halflife(lp_kp)

        kp_res = {}
        for lb in [30, 60]:
            kp_res[f"lb_{lb}"] = {}
            for cb in [0.0, 1.0, 2.0, 5.0]:
                net, pos, z = run_ko_pep_log_ratio(idf["KO"], idf["PEP"], lb, 2.0, 0.5, cb, 0.0, ann_bars)
                valid_net = net.iloc[lb:]
                tot_pct = float(((1.0 + valid_net).prod() - 1.0) * 100.0)
                sd = float(valid_net.std(ddof=1))
                ann_sh = float((valid_net.mean() / sd) * np.sqrt(ann_bars)) if sd > 0 else 0.0
                trades = float(pos.diff().abs().sum() / 2.0)
                kp_res[f"lb_{lb}"][f"{int(cb)}bps"] = {
                    "return_pct": round(tot_pct, 2),
                    "ann_sharpe": round(ann_sh, 2),
                    "trades": round(trades, 1),
                }

        bk_res = {}
        bk_curves: dict[str, pd.Series] = {}
        for cb in [0.0, 1.0, 2.0, 5.0]:
            net_bk, avg_tr = run_basket_statarb(idf, 30, 1.5, 0.25, cb, 0.0, ann_bars, exec_lag=1)
            valid_bk = net_bk.iloc[30:]
            tot_pct = float(((1.0 + valid_bk).prod() - 1.0) * 100.0)
            sd = float(valid_bk.std(ddof=1))
            ann_sh = float((valid_bk.mean() / sd) * np.sqrt(ann_bars)) if sd > 0 else 0.0
            bk_res[f"{int(cb)}bps"] = {
                "return_pct": round(tot_pct, 2),
                "ann_sharpe": round(ann_sh, 2),
                "avg_trades_per_stock": round(avg_tr, 1),
            }
            if interval in ("1m", "5m"):
                bk_curves[f"{int(cb)}bps"] = ((1.0 + valid_bk).cumprod() - 1.0) * 100.0

        # Lag-2 execution delay check (0 bps) to separate real micro mean-reversion from bid-ask bounce
        net_lag2, avg_tr_lag2 = run_basket_statarb(idf, 30, 1.5, 0.25, 0.0, 0.0, ann_bars, exec_lag=2)
        valid_lag2 = net_lag2.iloc[30:]
        tot_lag2 = float(((1.0 + valid_lag2).prod() - 1.0) * 100.0)
        sd_lag2 = float(valid_lag2.std(ddof=1))
        ann_sh_lag2 = float((valid_lag2.mean() / sd_lag2) * np.sqrt(ann_bars)) if sd_lag2 > 0 else 0.0
        bk_res["0bps_lag2"] = {
            "return_pct": round(tot_lag2, 2),
            "ann_sharpe": round(ann_sh_lag2, 2),
            "avg_trades_per_stock": round(avg_tr_lag2, 1),
        }
        if interval in ("1m", "5m"):
            bk_curves["0bps_lag2"] = ((1.0 + valid_lag2).cumprod() - 1.0) * 100.0

        intraday_summary[interval] = {
            "n_bars": int(len(idf)),
            "start": str(idf.index.min()),
            "end": str(idf.index.max()),
            "ko_pep_halflife_bars": round(hl, 1) if np.isfinite(hl) else None,
            "ko_pep": kp_res,
            "basket_lb30": bk_res,
        }

        if interval == "1m":
            base_idx = bk_curves["0bps"].index
            _, _, z1m = run_ko_pep_log_ratio(idf["KO"], idf["PEP"], 30, 2.0, 0.5, 0.0, 0.0, ann_bars)
            z1m_sub = z1m.loc[base_idx].fillna(0.0)
            s_idx = downsample_indices(len(base_idx), 200)
            for i in s_idx:
                ts = base_idx[i]
                intraday_1m_series.append({
                    "timestamp": str(ts)[:16],
                    "basket_0bps_pct": round(float(bk_curves["0bps"].iloc[i]), 3),
                    "basket_lag2_0bps_pct": round(float(bk_curves["0bps_lag2"].iloc[i]), 3),
                    "basket_1bps_pct": round(float(bk_curves["1bps"].iloc[i]), 3),
                    "basket_2bps_pct": round(float(bk_curves["2bps"].iloc[i]), 3),
                    "basket_5bps_pct": round(float(bk_curves["5bps"].iloc[i]), 3),
                    "ko_pep_z": round(float(z1m_sub.iloc[i]), 3),
                })

        if interval == "5m":
            base_idx = bk_curves["0bps"].index
            s_idx = downsample_indices(len(base_idx), 200)
            for i in s_idx:
                ts = base_idx[i]
                intraday_5m_series.append({
                    "timestamp": str(ts)[:16],
                    "basket_0bps_pct": round(float(bk_curves["0bps"].iloc[i]), 3),
                    "basket_lag2_0bps_pct": round(float(bk_curves["0bps_lag2"].iloc[i]), 3),
                    "basket_1bps_pct": round(float(bk_curves["1bps"].iloc[i]), 3),
                    "basket_2bps_pct": round(float(bk_curves["2bps"].iloc[i]), 3),
                    "basket_5bps_pct": round(float(bk_curves["5bps"].iloc[i]), 3),
                })

    years_total = len(df) / TRADING_DAYS_PER_YEAR
    kp_trades_yr = float(kp_pos_full.loc[eval_start:].diff().abs().sum() / 2.0 / years_total)
    bk_trades_yr = float(bk_trades_full / (len(df_full) / TRADING_DAYS_PER_YEAR))

    output = {
        "meta": {
            "tickers": TICKERS,
            "daily_start": df.index.min().strftime("%Y-%m-%d"),
            "daily_end": df.index.max().strftime("%Y-%m-%d"),
            "daily_trading_days": int(len(df)),
            "initial_capital": INITIAL_CAPITAL,
            "short_borrow_annual_pct": SHORT_BORROW_ANNUAL * 100.0,
            "ko_pep_trades_per_year": round(kp_trades_yr, 1),
            "basket_avg_trades_per_stock_year": round(bk_trades_yr, 1),
            "rolling_sharpe_window_days": rs_win,
        },
        "overall": overall_metrics,
        "eras": era_metrics,
        "cointegration_by_era": cointegration_by_era,
        "single_vs_basket_summary": single_vs_basket_summary,
        "drawdown_anatomy": drawdown_anatomy,
        "ratio_milestones": ratio_milestones,
        "intraday_summary": intraday_summary,
        "ko_pep_equity_series": ko_pep_equity_series,
        "basket_equity_series": basket_equity_series,
        "rolling_sharpe_series": rolling_sharpe_series,
        "micro_trade_1998": micro_trade_1998,
        "intraday_1m_series": intraday_1m_series,
        "intraday_5m_series": intraday_5m_series,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\n=== EPISODE 14 STAT-ARB BACKTEST ({output['meta']['daily_start']} -> {output['meta']['daily_end']}) ===")
    for k, m in overall_metrics.items():
        print(f"  {k:22s} | Final: ${m['final_equity']:9,.2f} | CAGR: {m['cagr_pct']:6.2f}% | Sharpe: {m['sharpe_ratio']:6.3f} | MaxDD: {m['max_drawdown_pct']:6.2f}%")
    print("\n=== INTRADAY LAG-1 vs LAG-2 & SPREAD CHECK (7-STOCK BASKET, LB=30) ===")
    for iv in ["1m", "5m", "1h"]:
        b = intraday_summary[iv]["basket_lb30"]
        print(
            f"  {iv:2s} | 0bps(L1)={b['0bps']['return_pct']:+6.2f}% (Sh {b['0bps']['ann_sharpe']:+6.2f}) | "
            f"0bps(L2)={b['0bps_lag2']['return_pct']:+6.2f}% (Sh {b['0bps_lag2']['ann_sharpe']:+6.2f}) | "
            f"1bps={b['1bps']['return_pct']:+6.2f}% | 2bps={b['2bps']['return_pct']:+6.2f}%"
        )
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

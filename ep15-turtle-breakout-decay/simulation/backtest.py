"""Backtest Episode 15: The Turtle Traders & Donchian Breakout Decay (1980-2026 Real Yahoo Finance Data).

Computes strictly causal (zero-lookahead) backtests across:
1. Long-horizon 46.8-year macro assets (1980-2026): ^GSPC (S&P 500), ^IXIC (NASDAQ), DX-Y.NYB (DXY), ^N225 (Nikkei)
   plus a US-calendar-aligned 4-Asset Macro Turtle Portfolio using `run_clean_close_turtle()` (immune to Yahoo Finance's
   pre-1990 `High == Low == Close` OHLC artifacts) showing the 3-era decay (1980-1999 -> 2000-2012 -> 2013-2026).
2. Apples-to-apples 8-Asset Volatility-Targeted Multi-Asset Turtle Ladder (2004-2026 US-calendar-synced:
   SPY, Gold, Oil, Copper, Corn, Wheat, TLT, EURUSD) comparing System 1 (20/10), System 1 + Skip Rule,
   and System 2 (55/20) across 0 / 2 / 5 / 10 bps per-side transaction costs.
3. Bitcoin (BTC-USD, 2015-2026) time-capsule test (Retail Frontier -> Perps -> 2024 Spot ETF decay).
4. Intraday Liquidity Sweep Microscope (SPY 1h & 5m, Gold 1h & 5m) with strict lag-1 vs lag-2 bounce checks
   comparing Classic 20-bar Breakout vs Counter-Breakout Sweep Fade.
5. Clean single-trade micro-window (1 entry, 1 exit on DXY 1991) + modern SPY stop-out whipsaw window.
"""

from __future__ import annotations

import json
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
    return pd.read_csv(path, index_col="Date", parse_dates=True).sort_index()


def compute_longest_underwater_years(equity: pd.Series, periods_per_year: float) -> float:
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
    r = returns.dropna()
    n = len(r)
    if n < 5:
        return {}
    eq = INITIAL_CAPITAL * (1.0 + r).cumprod()
    final_eq = float(eq.iloc[-1])
    total_ret_pct = (final_eq / INITIAL_CAPITAL - 1.0) * 100.0
    if isinstance(r.index, pd.DatetimeIndex) and len(r.index) >= 2:
        cal_days = (r.index[-1] - r.index[0]).total_seconds() / 86400.0
        years = max(cal_days / 365.25, n / periods_per_year) if cal_days > 0 else (n / periods_per_year)
        # Note: For daily/multi-year series, exact calendar span prevents holiday outer-join inflation
        years = cal_days / 365.25 if cal_days >= 30.0 else (n / periods_per_year)
    else:
        years = n / periods_per_year
    cagr_pct = ((final_eq / INITIAL_CAPITAL) ** (1.0 / years) - 1.0) * 100.0 if final_eq > 0 and years > 0 else -100.0
    std = float(r.std(ddof=1))
    ann_vol_pct = float(std * np.sqrt(periods_per_year) * 100.0)
    sharpe = float((r.mean() / std) * np.sqrt(periods_per_year)) if std > 0 else 0.0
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
) -> pd.Series:
    r = returns.dropna()
    std = float(r.std(ddof=1))
    ann_vol = std * np.sqrt(periods_per_year)
    if ann_vol <= 1e-12:
        return r
    return r * (target_ann_vol / ann_vol)


def run_clean_close_turtle(
    close: pd.Series,
    entry_win: int = 20,
    exit_win: int = 10,
    vol_win: int = 20,
    stop_sigma: float = 2.5,
    allow_short: bool = True,
    target_unit_ann_vol: float = 0.10,
    cost_bps: float = 2.0,
    exec_lag: int = 1,
) -> tuple[pd.Series, pd.Series, list[dict[str, Any]]]:
    """Close-only causal Donchian + 20d Close-Return Vol sizing.

    Immune to Yahoo Finance pre-1990 `High == Low == Close` OHLC artifacts.
    Signal observed at Close[t] acts at weight shifted by `exec_lag` (>=1) onto Close-to-Close returns.
    """
    if exec_lag < 1:
        raise ValueError("exec_lag must be >= 1 to preserve causality")

    c = close.astype(float)
    ret = c.pct_change().fillna(0.0).clip(-0.5, 0.5)
    vol = ret.rolling(vol_win).std().replace(0.0, np.nan)
    hi = c.rolling(entry_win).max().shift(1).values
    lo = c.rolling(entry_win).min().shift(1).values
    ehi = c.rolling(exit_win).max().shift(1).values
    elo = c.rolling(exit_win).min().shift(1).values

    cv = c.values
    vv = vol.values
    n = len(c)
    weights = np.zeros(n, dtype=float)
    cur = 0
    stop_px = np.nan
    unit_w = 0.0
    entry_px = 0.0
    entry_t = -1
    trades: list[dict[str, Any]] = []

    start_i = max(entry_win, vol_win) + 1
    for t in range(start_i, n):
        px = cv[t]
        v = vv[t]
        if np.isnan(v) or v <= 0 or px <= 0:
            cur = 0
            weights[t] = 0.0
            continue

        if cur == 1:
            if px <= stop_px or (not np.isnan(elo[t]) and px < elo[t]):
                trades.append(
                    {
                        "entry_date": str(c.index[entry_t])[:10],
                        "exit_date": str(c.index[t])[:10],
                        "dir": 1,
                        "ret_pct": round(float((px / entry_px - 1.0) * 100.0), 2),
                        "bars": int(t - entry_t),
                        "stopped": bool(px <= stop_px),
                    }
                )
                cur = 0
                stop_px = np.nan
        elif cur == -1:
            if px >= stop_px or (not np.isnan(ehi[t]) and px > ehi[t]):
                trades.append(
                    {
                        "entry_date": str(c.index[entry_t])[:10],
                        "exit_date": str(c.index[t])[:10],
                        "dir": -1,
                        "ret_pct": round(float((entry_px / px - 1.0) * 100.0), 2),
                        "bars": int(t - entry_t),
                        "stopped": bool(px >= stop_px),
                    }
                )
                cur = 0
                stop_px = np.nan

        if cur == 0:
            unit_w = min(1.5, (target_unit_ann_vol / np.sqrt(TRADING_DAYS_PER_YEAR)) / max(float(v), 1e-4))
            if not np.isnan(hi[t]) and px > hi[t]:
                cur = 1
                entry_px = px
                entry_t = t
                stop_px = px * (1.0 - stop_sigma * float(v))
            elif allow_short and not np.isnan(lo[t]) and px < lo[t]:
                cur = -1
                entry_px = px
                entry_t = t
                stop_px = px * (1.0 + stop_sigma * float(v))

        weights[t] = float(cur * unit_w)

    w_s = pd.Series(weights, index=c.index).shift(exec_lag).fillna(0.0)
    tc = w_s.diff().abs().fillna(0.0) * (cost_bps * 1e-4)
    return w_s * ret - tc, w_s, trades


def run_causal_turtle(
    df: pd.DataFrame,
    entry_win: int = 20,
    exit_win: int = 10,
    atr_win: int = 20,
    stop_n: float = 2.0,
    max_units: int = 4,
    pyramid_step_n: float = 0.5,
    allow_short: bool = True,
    use_s1_skip: bool = False,
    risk_per_unit: float = 0.005,
    cost_bps: float = 2.0,
    exec_lag: int = 1,
) -> tuple[pd.Series, pd.Series, list[dict[str, Any]], pd.DataFrame]:
    """Strictly causal Donchian OHLC + ATR-pyramided Turtle strategy for post-1990 clean OHLC series."""
    if exec_lag < 1:
        raise ValueError("exec_lag must be >= 1 to preserve causality")

    h = df["High"].astype(float).values
    l = df["Low"].astype(float).values
    c = df["Close"].astype(float).values
    n = len(df)

    tr = np.zeros(n, dtype=float)
    tr[0] = h[0] - l[0]
    for i in range(1, n):
        tr[i] = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))

    atr = pd.Series(tr, index=df.index).rolling(atr_win).mean().values
    don_hi = pd.Series(h, index=df.index).rolling(entry_win).max().shift(1).values
    don_lo = pd.Series(l, index=df.index).rolling(entry_win).min().shift(1).values
    ex_hi = pd.Series(h, index=df.index).rolling(exit_win).max().shift(1).values
    ex_lo = pd.Series(l, index=df.index).rolling(exit_win).min().shift(1).values

    weights = np.zeros(n, dtype=float)
    dirs = np.zeros(n, dtype=float)
    stops = np.full(n, np.nan, dtype=float)

    direction = 0
    units = 0
    last_entry_px = 0.0
    avg_entry_px = 0.0
    stop_px = np.nan
    unit_w = 0.0
    skip_next = False
    entry_t = -1
    trades: list[dict[str, Any]] = []

    start_i = max(entry_win, atr_win) + 1
    for t in range(start_i, n):
        px = c[t]
        n_val = atr[t]
        if np.isnan(n_val) or n_val <= 0 or px <= 0:
            direction = 0
            units = 0
            weights[t] = 0.0
            continue

        if direction == 1:
            if px <= stop_px or (not np.isnan(ex_lo[t]) and px < ex_lo[t]):
                ret_pct = (px / avg_entry_px - 1.0) * 100.0
                trades.append(
                    {
                        "entry_date": str(df.index[entry_t])[:10],
                        "exit_date": str(df.index[t])[:10],
                        "dir": 1,
                        "units": int(units),
                        "entry_px": round(float(avg_entry_px), 4),
                        "exit_px": round(float(px), 4),
                        "ret_pct": round(float(ret_pct), 2),
                        "bars": int(t - entry_t),
                        "stopped": bool(px <= stop_px),
                    }
                )
                skip_next = use_s1_skip and (ret_pct > 0.0)
                direction = 0
                units = 0
                stop_px = np.nan
        elif direction == -1:
            if px >= stop_px or (not np.isnan(ex_hi[t]) and px > ex_hi[t]):
                ret_pct = (avg_entry_px / px - 1.0) * 100.0
                trades.append(
                    {
                        "entry_date": str(df.index[entry_t])[:10],
                        "exit_date": str(df.index[t])[:10],
                        "dir": -1,
                        "units": int(units),
                        "entry_px": round(float(avg_entry_px), 4),
                        "exit_px": round(float(px), 4),
                        "ret_pct": round(float(ret_pct), 2),
                        "bars": int(t - entry_t),
                        "stopped": bool(px >= stop_px),
                    }
                )
                skip_next = use_s1_skip and (ret_pct > 0.0)
                direction = 0
                units = 0
                stop_px = np.nan

        if direction == 1 and units < max_units:
            if px >= last_entry_px + pyramid_step_n * n_val:
                units += 1
                avg_entry_px = ((units - 1) * avg_entry_px + px) / units
                last_entry_px = px
                stop_px = px - stop_n * n_val
        elif direction == -1 and units < max_units:
            if px <= last_entry_px - pyramid_step_n * n_val:
                units += 1
                avg_entry_px = ((units - 1) * avg_entry_px + px) / units
                last_entry_px = px
                stop_px = px + stop_n * n_val

        if direction == 0:
            daily_n_pct = n_val / px
            unit_w = min(1.5, risk_per_unit / max(daily_n_pct, 1e-4))
            if not np.isnan(don_hi[t]) and px > don_hi[t]:
                if skip_next:
                    skip_next = False
                else:
                    direction = 1
                    units = 1
                    last_entry_px = px
                    avg_entry_px = px
                    stop_px = px - stop_n * n_val
                    entry_t = t
            elif allow_short and not np.isnan(don_lo[t]) and px < don_lo[t]:
                if skip_next:
                    skip_next = False
                else:
                    direction = -1
                    units = 1
                    last_entry_px = px
                    avg_entry_px = px
                    stop_px = px + stop_n * n_val
                    entry_t = t

        dirs[t] = float(direction)
        weights[t] = float(direction * units * unit_w)
        stops[t] = float(stop_px) if not np.isnan(stop_px) else np.nan

    w_s = pd.Series(weights, index=df.index).shift(exec_lag).fillna(0.0)
    ret = df["Close"].astype(float).pct_change().fillna(0.0).clip(-0.5, 0.5)
    tc = w_s.diff().abs().fillna(0.0) * (cost_bps * 1e-4)
    strat_r = w_s * ret - tc

    diag = pd.DataFrame(
        {
            "close": c,
            "high": h,
            "low": l,
            "don_hi": don_hi,
            "don_lo": don_lo,
            "ex_hi": ex_hi,
            "ex_lo": ex_lo,
            "atr": atr,
            "raw_dir": dirs,
            "exec_weight": w_s.values,
            "stop_px": stops,
            "strat_ret": strat_r.values,
        },
        index=df.index,
    )
    return strat_r, w_s, trades, diag


def run_intraday_donchian_vs_fade(
    df: pd.DataFrame,
    entry_win: int = 20,
    exit_win: int = 10,
    cost_bps: float = 0.0,
    exec_lag: int = 1,
    fade: bool = False,
) -> tuple[pd.Series, pd.Series]:
    """Causal intraday 20-bar Donchian breakout vs Counter-Breakout Liquidity-Sweep Fade."""
    if exec_lag < 1:
        raise ValueError("exec_lag must be >= 1")
    h = df["High"].astype(float).rolling(entry_win).max().shift(1).values
    l = df["Low"].astype(float).rolling(entry_win).min().shift(1).values
    eh = df["High"].astype(float).rolling(exit_win).max().shift(1).values
    el = df["Low"].astype(float).rolling(exit_win).min().shift(1).values
    c = df["Close"].astype(float).values

    pos = np.zeros(len(df), dtype=float)
    cur = 0.0
    for i in range(entry_win + 1, len(df)):
        if cur == 1.0 and not np.isnan(el[i]) and c[i] < el[i]:
            cur = 0.0
        elif cur == -1.0 and not np.isnan(eh[i]) and c[i] > eh[i]:
            cur = 0.0
        if cur == 0.0:
            if not np.isnan(h[i]) and c[i] > h[i]:
                cur = -1.0 if fade else 1.0
            elif not np.isnan(l[i]) and c[i] < l[i]:
                cur = 1.0 if fade else -1.0
        pos[i] = cur

    w_s = pd.Series(pos, index=df.index).shift(exec_lag).fillna(0.0)
    ret = df["Close"].astype(float).pct_change().fillna(0.0).clip(-0.2, 0.2)
    tc = w_s.diff().abs().fillna(0.0) * (cost_bps * 1e-4)
    return w_s * ret - tc, w_s


def summarize_trades(trades: list[dict[str, Any]]) -> dict[str, Any]:
    if not trades:
        return {"count": 0, "win_rate_pct": 0.0, "payoff_ratio": 0.0, "avg_win_pct": 0.0, "avg_loss_pct": 0.0}
    wins = [t["ret_pct"] for t in trades if t["ret_pct"] > 0]
    losses = [t["ret_pct"] for t in trades if t["ret_pct"] <= 0]
    avg_w = float(np.mean(wins)) if wins else 0.0
    avg_l = float(np.mean(losses)) if losses else 0.0
    payoff = round(avg_w / abs(avg_l), 2) if avg_l < 0 else 0.0
    return {
        "count": len(trades),
        "win_rate_pct": round(float(len(wins) / len(trades) * 100.0), 1),
        "payoff_ratio": float(payoff),
        "avg_win_pct": round(avg_w, 2),
        "avg_loss_pct": round(avg_l, 2),
        "avg_bars": round(float(np.mean([t["bars"] for t in trades])), 1),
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


def build_equity_and_dd(ret: pd.Series) -> tuple[pd.Series, pd.Series]:
    eq = INITIAL_CAPITAL * (1.0 + ret).cumprod()
    dd = (eq / eq.cummax() - 1.0) * 100.0
    return eq, dd


def main() -> None:
    print("Loading daily OHLC datasets...", flush=True)
    sp500 = load_ohlc(DAILY_DIR / "sp500.csv")
    dxy = load_ohlc(DAILY_DIR / "dxy.csv")
    nasdaq = load_ohlc(DAILY_DIR / "nasdaq.csv")
    nikkei = load_ohlc(DAILY_DIR / "nikkei.csv")
    btc = load_ohlc(DAILY_DIR / "btc.csv")

    # Align ALL 46.8-year macro series strictly onto US Master Calendar (sp500.index)
    us_cal_46y = sp500.index
    macro_closes = {
        "SP500": sp500["Close"].reindex(us_cal_46y).ffill().dropna(),
        "NASDAQ": nasdaq["Close"].reindex(us_cal_46y).ffill().dropna(),
        "DXY": dxy["Close"].reindex(us_cal_46y).ffill().dropna(),
        "NIKKEI": nikkei["Close"].reindex(us_cal_46y).ffill().dropna(),
    }

    print("Running 46.8-year Clean Close-Vol Macro Turtle tests (immune to pre-1990 H==L artifacts)...", flush=True)
    macro_eras = [
        ("1980-1999 (Golden Trend Era)", "1980-02-01", "1999-12-31"),
        ("2000-2012 (Post-Book & Quant Quake)", "2000-01-01", "2012-12-31"),
        ("2013-2026 (HFT & Sweep Era)", "2013-01-01", "2026-12-31"),
    ]

    long_horizon_summary: dict[str, Any] = {}
    s1_dict: dict[str, pd.Series] = {}
    s1_0_dict: dict[str, pd.Series] = {}
    s2_dict: dict[str, pd.Series] = {}

    for asset_name, c_series in macro_closes.items():
        r1, _, tr1 = run_clean_close_turtle(c_series, 20, 10, 20, 2.5, True, 0.10, 2.0, 1)
        r1_0, _, _ = run_clean_close_turtle(c_series, 20, 10, 20, 2.5, True, 0.10, 0.0, 1)
        r2, _, tr2 = run_clean_close_turtle(c_series, 55, 20, 20, 2.5, True, 0.10, 2.0, 1)
        s1_dict[asset_name] = r1
        s1_0_dict[asset_name] = r1_0
        s2_dict[asset_name] = r2

        long_horizon_summary[asset_name] = {
            "full_sys1": {**compute_metrics(r1), **summarize_trades(tr1)},
            "full_sys2": {**compute_metrics(r2), **summarize_trades(tr2)},
            "eras": {
                elbl: {
                    "sys1": compute_metrics(r1.loc[s0:s1]),
                    "sys2": compute_metrics(r2.loc[s0:s1]),
                }
                for elbl, s0, s1 in macro_eras
            },
        }

    sp_lo, _, sp_lo_tr = run_clean_close_turtle(macro_closes["SP500"], 20, 10, 20, 2.5, False, 0.10, 2.0, 1)
    long_horizon_summary["SP500_LONG_ONLY"] = {
        "full_sys1": {**compute_metrics(sp_lo), **summarize_trades(sp_lo_tr)},
        "eras": {elbl: compute_metrics(sp_lo.loc[s0:s1]) for elbl, s0, s1 in macro_eras},
    }

    # 4-Asset Macro Portfolio aligned strictly onto US master calendar (1980-02-01 .. 2026-12-01)
    m4_s1_raw = pd.DataFrame(s1_dict).reindex(us_cal_46y).loc["1980-02-01":].fillna(0.0).mean(axis=1)
    m4_s1_0_raw = pd.DataFrame(s1_0_dict).reindex(us_cal_46y).loc["1980-02-01":].fillna(0.0).mean(axis=1)
    m4_s2_raw = pd.DataFrame(s2_dict).reindex(us_cal_46y).loc["1980-02-01":].fillna(0.0).mean(axis=1)
    m4_s1_10v = scale_to_target_vol(m4_s1_raw, 0.10)
    m4_s1_0_10v = scale_to_target_vol(m4_s1_0_raw, 0.10)
    m4_s2_10v = scale_to_target_vol(m4_s2_raw, 0.10)

    macro_portfolio_46y = {
        "sys1_2bps_10v_full": compute_metrics(m4_s1_10v),
        "sys1_0bps_10v_full": compute_metrics(m4_s1_0_10v),
        "sys2_2bps_10v_full": compute_metrics(m4_s2_10v),
        "eras": {
            elbl: {
                "sys1_2bps_10v": compute_metrics(m4_s1_10v.loc[s0:s1]),
                "sys2_2bps_10v": compute_metrics(m4_s2_10v.loc[s0:s1]),
            }
            for elbl, s0, s1 in macro_eras
        },
    }

    # 2. Apples-to-Apples 8-Asset Diversified Turtle Ladder (2004-2026 synced on SPY US master calendar)
    print("Running 8-asset diversified multi-asset ladder (2004-2026, US master calendar)...", flush=True)
    universe_8 = ["spy", "gold", "oil", "copper", "corn", "wheat", "tlt", "eurusd"]
    adfs = {a: load_ohlc(DAILY_DIR / f"{a}.csv") for a in universe_8}
    us_cal_2004 = adfs["spy"].loc["2004-01-01":].index

    def build_8asset_series(entry_w: int, exit_w: int, skip: bool, bps: float):
        rets = {}
        asset_stats = {}
        for a, df in adfs.items():
            r, _, tr, _ = run_causal_turtle(df, entry_w, exit_w, 20, 2.0, 4, 0.5, True, skip, 0.005, bps)
            r_sub = r.reindex(us_cal_2004).fillna(0.0)
            rets[a] = r_sub
            asset_stats[a.upper()] = {**compute_metrics(r_sub), **summarize_trades(tr)}
        port_raw = pd.DataFrame(rets, index=us_cal_2004).mean(axis=1)
        port_10v = scale_to_target_vol(port_raw, 0.10)
        return port_raw, port_10v, asset_stats

    _, p8_s1_0_10v, _ = build_8asset_series(20, 10, False, 0.0)
    _, p8_s1_2_10v, p8_s1_assets = build_8asset_series(20, 10, False, 2.0)
    _, p8_s1_5_10v, _ = build_8asset_series(20, 10, False, 5.0)
    _, p8_s1_10_10v, _ = build_8asset_series(20, 10, False, 10.0)
    _, p8_skip_2_10v, _ = build_8asset_series(20, 10, True, 2.0)
    _, p8_s2_0_10v, _ = build_8asset_series(55, 20, False, 0.0)
    _, p8_s2_2_10v, p8_s2_assets = build_8asset_series(55, 20, False, 2.0)
    _, p8_s2_5_10v, _ = build_8asset_series(55, 20, False, 5.0)

    spy_sub = adfs["spy"]
    spy_r1_2, _, _, _ = run_causal_turtle(spy_sub, 20, 10, 20, 2.0, 4, 0.5, True, False, 0.005, 2.0)
    spy_2004_10v = scale_to_target_vol(spy_r1_2.reindex(us_cal_2004).fillna(0.0), 0.10)
    spy_bh_2004 = spy_sub["Close"].pct_change().fillna(0.0).reindex(us_cal_2004).fillna(0.0)

    eras_8 = [
        ("2004-2012", "2004-01-01", "2012-12-31"),
        ("2013-2019", "2013-01-01", "2019-12-31"),
        ("2020-2026", "2020-01-01", "2026-12-31"),
    ]

    portfolio_8asset_ladder = {
        "step1_single_spy_sys1_2bps_10v": compute_metrics(spy_2004_10v),
        "step2_8asset_sys1_0bps_10v": compute_metrics(p8_s1_0_10v),
        "step2_8asset_sys1_2bps_10v": compute_metrics(p8_s1_2_10v),
        "step2_8asset_sys1_5bps_10v": compute_metrics(p8_s1_5_10v),
        "step2_8asset_sys1_10bps_10v": compute_metrics(p8_s1_10_10v),
        "step2b_8asset_sys1_skip_2bps_10v": compute_metrics(p8_skip_2_10v),
        "step3_8asset_sys2_0bps_10v": compute_metrics(p8_s2_0_10v),
        "step3_8asset_sys2_2bps_10v": compute_metrics(p8_s2_2_10v),
        "step3_8asset_sys2_5bps_10v": compute_metrics(p8_s2_5_10v),
        "spy_buy_and_hold_2004_2026": compute_metrics(spy_bh_2004),
        "by_era": {
            lbl: {
                "sys1_2bps_10v": compute_metrics(p8_s1_2_10v.loc[a:b]),
                "sys2_2bps_10v": compute_metrics(p8_s2_2_10v.loc[a:b]),
            }
            for lbl, a, b in eras_8
        },
        "single_asset_breakdown_sys1": p8_s1_assets,
        "single_asset_breakdown_sys2": p8_s2_assets,
    }

    # 3. Bitcoin (BTC-USD) Uncrowded-to-Institutional Time Capsule (5 bps)
    print("Running BTC time-capsule test (2015-2026)...", flush=True)
    btc_r1, _, _, _ = run_causal_turtle(btc, 20, 10, 20, 2.0, 4, 0.5, True, False, 0.005, 5.0)
    btc_r2, _, _, _ = run_causal_turtle(btc, 55, 20, 20, 2.0, 4, 0.5, True, False, 0.005, 5.0)
    btc_eras = [
        ("2015-2019 (Retail Frontier)", "2015-01-01", "2019-12-31"),
        ("2020-2023 (Perps & Early Funds)", "2020-01-01", "2023-12-31"),
        ("2024-2026 (Spot ETF Institutional)", "2024-01-01", "2026-12-31"),
    ]
    btc_time_capsule = {
        "full_sys1_5bps": compute_metrics(btc_r1.loc["2015-01-01":], 365.0),
        "full_sys2_5bps": compute_metrics(btc_r2.loc["2015-01-01":], 365.0),
        "eras": {
            lbl: {
                "sys1": compute_metrics(btc_r1.loc[a:b], 365.0),
                "sys2": compute_metrics(btc_r2.loc[a:b], 365.0),
            }
            for lbl, a, b in btc_eras
        },
    }

    # 4. Intraday Liquidity Sweep Microscope (SPY 1h & 5m, Gold 1h & 5m, strict lag-1 vs lag-2)
    print("Running intraday liquidity-sweep microscope (lag-1 vs lag-2)...", flush=True)
    intraday_microscope: dict[str, Any] = {}
    intraday_configs = [
        ("spy_1h", INTRADAY_DIR / "spy_1h.csv", 252.0 * 7.0),
        ("spy_5m", INTRADAY_DIR / "spy_5m.csv", 252.0 * 78.0),
        ("gold_1h", INTRADAY_DIR / "gold_1h.csv", 252.0 * 23.0),
        ("gold_5m", INTRADAY_DIR / "gold_5m.csv", 252.0 * 23.0 * 12.0),
    ]
    for key, csv_path, ann in intraday_configs:
        idf = load_ohlc(csv_path)
        entry_res: dict[str, Any] = {"n_bars": int(len(idf))}
        for mode_name, fade_flag in [("breakout", False), ("fade_sweep", True)]:
            r_l1_0, _ = run_intraday_donchian_vs_fade(idf, 20, 10, cost_bps=0.0, exec_lag=1, fade=fade_flag)
            r_l2_0, _ = run_intraday_donchian_vs_fade(idf, 20, 10, cost_bps=0.0, exec_lag=2, fade=fade_flag)
            r_l2_2, _ = run_intraday_donchian_vs_fade(idf, 20, 10, cost_bps=2.0, exec_lag=2, fade=fade_flag)
            entry_res[mode_name] = {
                "0bps_lag1": compute_metrics(r_l1_0, ann),
                "0bps_lag2": compute_metrics(r_l2_0, ann),
                "2bps_lag2": compute_metrics(r_l2_2, ann),
            }
        intraday_microscope[key] = entry_res

    spy_1h_df = load_ohlc(INTRADAY_DIR / "spy_1h.csv")
    gold_1h_df = load_ohlc(INTRADAY_DIR / "gold_1h.csv")
    r_spy1h_bo_0, _ = run_intraday_donchian_vs_fade(spy_1h_df, 20, 10, 0.0, 2, False)
    r_spy1h_bo_2, _ = run_intraday_donchian_vs_fade(spy_1h_df, 20, 10, 2.0, 2, False)
    r_spy1h_fd_0, _ = run_intraday_donchian_vs_fade(spy_1h_df, 20, 10, 0.0, 2, True)
    r_spy1h_fd_2, _ = run_intraday_donchian_vs_fade(spy_1h_df, 20, 10, 2.0, 2, True)
    r_gld1h_bo_2, _ = run_intraday_donchian_vs_fade(gold_1h_df, 20, 10, 2.0, 2, False)
    r_gld1h_fd_2, _ = run_intraday_donchian_vs_fade(gold_1h_df, 20, 10, 2.0, 2, True)

    eq_spy_bo0 = ((1.0 + r_spy1h_bo_0).cumprod() - 1.0) * 100.0
    eq_spy_bo2 = ((1.0 + r_spy1h_bo_2).cumprod() - 1.0) * 100.0
    eq_spy_fd0 = ((1.0 + r_spy1h_fd_0).cumprod() - 1.0) * 100.0
    eq_spy_fd2 = ((1.0 + r_spy1h_fd_2).cumprod() - 1.0) * 100.0
    eq_gld_bo2 = ((1.0 + r_gld1h_bo_2).cumprod() - 1.0) * 100.0
    eq_gld_fd2 = ((1.0 + r_gld1h_fd_2).cumprod() - 1.0) * 100.0

    idx_1h = downsample_indices(len(spy_1h_df), 200)
    intraday_1h_series = [
        {
            "date": str(spy_1h_df.index[i])[:16],
            "spy_breakout_0bps_pct": round(float(eq_spy_bo0.iloc[i]), 2),
            "spy_breakout_2bps_pct": round(float(eq_spy_bo2.iloc[i]), 2),
            "spy_fade_0bps_pct": round(float(eq_spy_fd0.iloc[i]), 2),
            "spy_fade_2bps_pct": round(float(eq_spy_fd2.iloc[i]), 2),
        }
        for i in idx_1h
    ]

    idx_g1h = downsample_indices(len(gold_1h_df), 200)
    gold_1h_series = [
        {
            "date": str(gold_1h_df.index[i])[:16],
            "gold_breakout_2bps_pct": round(float(eq_gld_bo2.iloc[i]), 2),
            "gold_fade_2bps_pct": round(float(eq_gld_fd2.iloc[i]), 2),
        }
        for i in idx_g1h
    ]

    # 5. Breakout 5-day Failure Rate by Decade on SP500
    print("Computing 20-day breakout fakeout rates by decade...", flush=True)
    sp_hi20 = sp500["High"].rolling(20).max().shift(1)
    fakeout_by_era = {}
    for lbl, s0, s1 in [
        ("1980-1992", "1980-01-01", "1992-12-31"),
        ("1993-2005", "1993-01-01", "2005-12-31"),
        ("2006-2015", "2006-01-01", "2015-12-31"),
        ("2016-2026", "2016-01-01", "2026-12-31"),
    ]:
        c_arr = sp500.loc[s0:s1, "Close"].values
        h_arr = sp_hi20.loc[s0:s1].values
        ev, f3, f5 = 0, 0, 0
        i = 21
        while i < len(c_arr) - 6:
            if not np.isnan(h_arr[i]) and c_arr[i] > h_arr[i]:
                ev += 1
                if np.min(c_arr[i + 1 : i + 4]) < h_arr[i]:
                    f3 += 1
                if np.min(c_arr[i + 1 : i + 6]) < h_arr[i]:
                    f5 += 1
                i += 5
            else:
                i += 1
        fakeout_by_era[lbl] = {
            "breakout_events": ev,
            "fail_3d_pct": round(float(f3 / max(1, ev) * 100.0), 1),
            "fail_5d_pct": round(float(f5 / max(1, ev) * 100.0), 1),
        }

    # 6. Clean 1-Trade Micro-Window (DXY 1991: flat -> entry 1991-02-22 -> exit 1991-05-15 -> flat)
    _, _, _, dxy_1u_diag = run_causal_turtle(dxy, 20, 10, 20, 2.0, 1, 0.5, True, False, 0.01, 2.0)
    win_dxy = dxy_1u_diag.loc["1991-02-19":"1991-05-24"].copy()
    win_dxy["cum_pnl_pct"] = ((1.0 + win_dxy["strat_ret"]).cumprod() - 1.0) * 100.0
    micro_trade_1991 = [
        {
            "date": str(dt)[:10],
            "close": round(float(row["close"]), 3),
            "don_hi": round(float(row["don_hi"]), 3) if pd.notna(row["don_hi"]) else None,
            "don_lo": round(float(row["don_lo"]), 3) if pd.notna(row["don_lo"]) else None,
            "ex_lo": round(float(row["ex_lo"]), 3) if pd.notna(row["ex_lo"]) else None,
            "stop_px": round(float(row["stop_px"]), 3) if pd.notna(row["stop_px"]) else None,
            "pos": int(row["raw_dir"]),
            "cum_pnl_pct": round(float(row["cum_pnl_pct"]), 2),
        }
        for dt, row in win_dxy.iterrows()
    ]

    # Modern Whipsaw Window: SPY 2025-10-15 .. 2026-01-25 (consecutive stop-outs)
    _, _, _, spy_1u_diag = run_causal_turtle(adfs["spy"], 20, 10, 20, 2.0, 1, 0.5, True, False, 0.01, 2.0)
    win_spy = spy_1u_diag.loc["2025-10-15":"2026-01-25"].copy()
    win_spy["cum_pnl_pct"] = ((1.0 + win_spy["strat_ret"]).cumprod() - 1.0) * 100.0
    whipsaw_window_spy = [
        {
            "date": str(dt)[:10],
            "close": round(float(row["close"]), 2),
            "don_hi": round(float(row["don_hi"]), 2) if pd.notna(row["don_hi"]) else None,
            "ex_lo": round(float(row["ex_lo"]), 2) if pd.notna(row["ex_lo"]) else None,
            "stop_px": round(float(row["stop_px"]), 2) if pd.notna(row["stop_px"]) else None,
            "pos": int(row["raw_dir"]),
            "cum_pnl_pct": round(float(row["cum_pnl_pct"]), 2),
        }
        for dt, row in win_spy.iterrows()
    ]

    # 7. Dense equity series (220+ pts) for Remotion progressive charts
    common_46y = m4_s1_10v.index
    eq_dxy1, dd_dxy1 = build_equity_and_dd(s1_dict["DXY"].reindex(common_46y).fillna(0.0))
    eq_nas1, _ = build_equity_and_dd(s1_dict["NASDAQ"].reindex(common_46y).fillna(0.0))
    eq_sp1, _ = build_equity_and_dd(s1_dict["SP500"].reindex(common_46y).fillna(0.0))
    eq_m4_s1, dd_m4_s1 = build_equity_and_dd(m4_s1_10v)
    eq_m4_s2, _ = build_equity_and_dd(m4_s2_10v)

    idx_46y = downsample_indices(
        len(common_46y),
        230,
        [
            int(common_46y.searchsorted(pd.Timestamp("2000-01-03"))),
            int(common_46y.searchsorted(pd.Timestamp("2013-01-02"))),
        ],
    )
    macro_46y_series = [
        {
            "date": str(common_46y[i])[:10],
            "dxy_sys1": round(float(eq_dxy1.iloc[i]), 2),
            "nasdaq_sys1": round(float(eq_nas1.iloc[i]), 2),
            "sp500_sys1": round(float(eq_sp1.iloc[i]), 2),
            "macro4_sys1_10v": round(float(eq_m4_s1.iloc[i]), 2),
            "macro4_sys2_10v": round(float(eq_m4_s2.iloc[i]), 2),
            "macro4_sys1_dd_pct": round(float(dd_m4_s1.iloc[i]), 2),
            "dxy_sys1_dd_pct": round(float(dd_dxy1.iloc[i]), 2),
        }
        for i in idx_46y
    ]

    eq_spy_10v, _ = build_equity_and_dd(spy_2004_10v)
    eq_8_s1_0, _ = build_equity_and_dd(p8_s1_0_10v)
    eq_8_s1_2, dd_8_s1_2 = build_equity_and_dd(p8_s1_2_10v)
    eq_8_s1_5, _ = build_equity_and_dd(p8_s1_5_10v)
    eq_8_s2_2, dd_8_s2_2 = build_equity_and_dd(p8_s2_2_10v)

    common_8 = p8_s1_2_10v.index
    idx_8 = downsample_indices(
        len(common_8),
        220,
        [
            int(common_8.searchsorted(pd.Timestamp("2013-01-02"))),
            int(common_8.searchsorted(pd.Timestamp("2020-01-02"))),
        ],
    )
    portfolio_8asset_series = [
        {
            "date": str(common_8[i])[:10],
            "spy_sys1_10v": round(float(eq_spy_10v.iloc[i]), 2),
            "port8_sys1_0bps_10v": round(float(eq_8_s1_0.iloc[i]), 2),
            "port8_sys1_2bps_10v": round(float(eq_8_s1_2.iloc[i]), 2),
            "port8_sys1_5bps_10v": round(float(eq_8_s1_5.iloc[i]), 2),
            "port8_sys2_2bps_10v": round(float(eq_8_s2_2.iloc[i]), 2),
            "port8_sys1_dd_pct": round(float(dd_8_s1_2.iloc[i]), 2),
            "port8_sys2_dd_pct": round(float(dd_8_s2_2.iloc[i]), 2),
        }
        for i in idx_8
    ]

    def roll_sharpe(r: pd.Series, win: int = 756) -> pd.Series:
        return (r.rolling(win).mean() / r.rolling(win).std().replace(0, np.nan)) * np.sqrt(TRADING_DAYS_PER_YEAR)

    rs_dxy = roll_sharpe(s1_dict["DXY"].reindex(common_46y).fillna(0.0)).fillna(0.0)
    rs_nas = roll_sharpe(s1_dict["NASDAQ"].reindex(common_46y).fillna(0.0)).fillna(0.0)
    rs_m4_s1 = roll_sharpe(m4_s1_10v).fillna(0.0)
    rs_m4_s2 = roll_sharpe(m4_s2_10v).fillna(0.0)

    idx_rs = downsample_indices(len(common_46y), 220)
    rolling_sharpe_series = [
        {
            "date": str(common_46y[i])[:10],
            "dxy_sys1": round(float(rs_dxy.iloc[i]), 3),
            "nasdaq_sys1": round(float(rs_nas.iloc[i]), 3),
            "macro4_sys1": round(float(rs_m4_s1.iloc[i]), 3),
            "macro4_sys2": round(float(rs_m4_s2.iloc[i]), 3),
        }
        for i in idx_rs
        if i >= 756
    ]

    btc_sub = btc_r1.loc["2015-01-01":]
    eq_btc1, dd_btc1 = build_equity_and_dd(btc_sub)
    eq_btc2, _ = build_equity_and_dd(btc_r2.loc["2015-01-01":])
    idx_btc = downsample_indices(
        len(btc_sub),
        200,
        [int(btc_sub.index.searchsorted(pd.Timestamp("2024-01-11")))],
    )
    btc_series = [
        {
            "date": str(btc_sub.index[i])[:10],
            "btc_sys1_5bps": round(float(eq_btc1.iloc[i]), 2),
            "btc_sys2_5bps": round(float(eq_btc2.iloc[i]), 2),
            "btc_sys1_dd_pct": round(float(dd_btc1.iloc[i]), 2),
        }
        for i in idx_btc
    ]

    results = {
        "metadata": {
            "source": "Yahoo Finance (auto_adjust=True OHLC / Close-Vol Clean pre-1990)",
            "long_horizon_range": f"{str(common_46y[0])[:10]} to {str(common_46y[-1])[:10]}",
            "portfolio_8asset_range": f"{str(common_8[0])[:10]} to {str(common_8[-1])[:10]}",
            "universe_8": [u.upper() for u in universe_8],
            "n_bars_sp500": int(len(sp500)),
            "n_bars_dxy": int(len(dxy)),
            "n_bars_spy_1h": int(len(spy_1h_df)),
            "n_bars_gold_1h": int(len(gold_1h_df)),
        },
        "long_horizon_summary": long_horizon_summary,
        "macro_portfolio_46y": macro_portfolio_46y,
        "portfolio_8asset_ladder": portfolio_8asset_ladder,
        "btc_time_capsule": btc_time_capsule,
        "intraday_microscope": intraday_microscope,
        "fakeout_by_era_sp500": fakeout_by_era,
        "micro_trade_1991_dxy": micro_trade_1991,
        "whipsaw_window_spy": whipsaw_window_spy,
        "macro_46y_series": macro_46y_series,
        "portfolio_8asset_series": portfolio_8asset_series,
        "rolling_sharpe_series": rolling_sharpe_series,
        "btc_series": btc_series,
        "intraday_1h_series": intraday_1h_series,
        "gold_1h_series": gold_1h_series,
    }

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved complete Episode 15 backtest results -> {OUT_JSON}", flush=True)
    print("\n=== KEY HEADLINE METRICS (VERIFIED CLEAN) ===")
    print("NASDAQ 1980-1999 S1:", long_horizon_summary["NASDAQ"]["eras"]["1980-1999 (Golden Trend Era)"]["sys1"])
    print("NASDAQ 2013-2026 S1:", long_horizon_summary["NASDAQ"]["eras"]["2013-2026 (HFT & Sweep Era)"]["sys1"])
    print("DXY    1980-1999 S1:", long_horizon_summary["DXY"]["eras"]["1980-1999 (Golden Trend Era)"]["sys1"])
    print("DXY    2013-2026 S1:", long_horizon_summary["DXY"]["eras"]["2013-2026 (HFT & Sweep Era)"]["sys1"])
    print("SP500  FULL L+S  S1:", long_horizon_summary["SP500"]["full_sys1"])
    print("SP500  FULL L-ON S1:", long_horizon_summary["SP500_LONG_ONLY"]["full_sys1"])
    print("4-Macro 46y S1(10V):", macro_portfolio_46y["sys1_2bps_10v_full"])
    print("4-Macro 46y S2(10V):", macro_portfolio_46y["sys2_2bps_10v_full"])
    print("8-Asset 2004-2026 S1(2bps,10V):", portfolio_8asset_ladder["step2_8asset_sys1_2bps_10v"])
    print("8-Asset 2004-2026 S2(2bps,10V):", portfolio_8asset_ladder["step3_8asset_sys2_2bps_10v"])
    print("BTC 2020-2023 S1:", btc_time_capsule["eras"]["2020-2023 (Perps & Early Funds)"]["sys1"])
    print("BTC 2024-2026 S1:", btc_time_capsule["eras"]["2024-2026 (Spot ETF Institutional)"]["sys1"])
    print("SPY  1h Breakout(lag2,2bps):", intraday_microscope["spy_1h"]["breakout"]["2bps_lag2"])
    print("SPY  1h Fade    (lag2,2bps):", intraday_microscope["spy_1h"]["fade_sweep"]["2bps_lag2"])
    print("GOLD 1h Breakout(lag2,2bps):", intraday_microscope["gold_1h"]["breakout"]["2bps_lag2"])
    print("micro_trade_1991_dxy transitions:", sum(1 for i in range(1, len(micro_trade_1991)) if micro_trade_1991[i]["pos"] != micro_trade_1991[i - 1]["pos"]), "final PnL:", micro_trade_1991[-1]["cum_pnl_pct"])


if __name__ == "__main__":
    main()

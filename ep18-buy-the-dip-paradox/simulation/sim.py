"""
Episode 18: Why Buying at All-Time Highs Beats "Buying the Dip"
Real-data empirical backtest (1950-2026) + 50,000-path Monte Carlo simulation.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DAILY_DIR = DATA_DIR / "daily"
RESULTS_PATH = DATA_DIR / "results.json"


def load_series(filename: str) -> pd.DataFrame:
    df = pd.read_csv(DAILY_DIR / filename, parse_dates=["Date"])
    df = df.sort_values("Date").dropna(subset=["Close"]).reset_index(drop=True)
    return df


def resample_151(values: np.ndarray, dates: list[str] | None = None) -> list[dict] | list[float]:
    n = len(values)
    idx = np.round(np.linspace(0, n - 1, 151)).astype(int)
    if dates is None:
        return [round(float(values[i]), 4) for i in idx]
    return [{"date": dates[i], "value": round(float(values[i]), 2)} for i in idx]


def compute_ath_forward_returns(df: pd.DataFrame) -> dict:
    close = df["Close"].values
    ath = np.maximum.accumulate(close)
    is_ath = close >= ath
    horizons = [(252, "1y"), (756, "3y"), (1260, "5y")]
    out = {
        "total_days": int(len(close)),
        "ath_days": int(is_ath.sum()),
        "ath_pct": round(float(is_ath.mean() * 100), 2),
        "horizons": {},
    }
    for h, label in horizons:
        fwd = close[h:] / close[:-h] - 1.0
        ath_m = is_ath[:-h]
        non_m = ~ath_m
        out["horizons"][label] = {
            "ath_mean_pct": round(float(fwd[ath_m].mean() * 100), 2),
            "ath_median_pct": round(float(np.median(fwd[ath_m]) * 100), 2),
            "ath_win_rate_pct": round(float((fwd[ath_m] > 0).mean() * 100), 1),
            "non_ath_mean_pct": round(float(fwd[non_m].mean() * 100), 2),
            "non_ath_median_pct": round(float(np.median(fwd[non_m]) * 100), 2),
            "non_ath_win_rate_pct": round(float((fwd[non_m] > 0).mean() * 100), 1),
        }
    return out


def compute_lump_sum_wait_for_dip(df: pd.DataFrame, irx_df: pd.DataFrame | None = None) -> dict:
    close = df["Close"].values
    dates = df["Date"].dt.strftime("%Y-%m-%d").values
    n = len(close)
    horizon = 2520  # 10 trading years

    # Map daily risk-free rate from IRX (annualized % -> daily factor)
    if irx_df is not None:
        merged = pd.merge_asof(
            df[["Date"]],
            irx_df[["Date", "Close"]].rename(columns={"Close": "irx"}),
            on="Date",
            direction="backward",
        )
        irx_ann = merged["irx"].fillna(0.0).values / 100.0
        daily_rf = (1.0 + np.maximum(irx_ann, 0.0)) ** (1.0 / 252.0) - 1.0
    else:
        daily_rf = np.zeros(n)

    thresholds = [0.05, 0.10, 0.15, 0.20, 0.30]
    summary = {}
    for dip in thresholds:
        wins_wait_zero = 0
        wins_wait_tbill = 0
        dip_higher_than_day0 = 0
        never_dipped = 0
        diffs_zero = []
        diffs_tbill = []
        wait_days_list = []
        total = 0

        for i in range(0, n - horizon, 21):
            p0 = close[i]
            peak = p0
            bought_idx = None
            cash_factor = 1.0
            for j in range(i + 1, i + horizon):
                cash_factor *= 1.0 + daily_rf[j]
                if close[j] > peak:
                    peak = close[j]
                if close[j] <= peak * (1.0 - dip):
                    bought_idx = j
                    break

            end_p = close[i + horizon]
            r_now = end_p / p0 - 1.0

            if bought_idx is not None:
                bought_p = close[bought_idx]
                r_wait_zero = end_p / bought_p - 1.0
                r_wait_tbill = cash_factor * (end_p / bought_p) - 1.0
                if bought_p > p0:
                    dip_higher_than_day0 += 1
                wait_days_list.append(bought_idx - i)
            else:
                never_dipped += 1
                r_wait_zero = 0.0
                r_wait_tbill = float(np.prod(1.0 + daily_rf[i + 1 : i + horizon]) - 1.0)
                wait_days_list.append(horizon)

            if r_wait_zero > r_now:
                wins_wait_zero += 1
            if r_wait_tbill > r_now:
                wins_wait_tbill += 1
            diffs_zero.append(r_wait_zero - r_now)
            diffs_tbill.append(r_wait_tbill - r_now)
            total += 1

        summary[f"dip_{int(dip*100)}"] = {
            "dip_pct": int(dip * 100),
            "windows": total,
            "buy_today_win_rate_zero_cash_pct": round((1.0 - wins_wait_zero / total) * 100, 1),
            "buy_today_win_rate_tbill_pct": round((1.0 - wins_wait_tbill / total) * 100, 1),
            "dip_price_higher_than_day0_pct": round((dip_higher_than_day0 / total) * 100, 1),
            "never_dipped_pct": round((never_dipped / total) * 100, 1),
            "avg_10y_drag_zero_cash_pct": round(float(np.mean(diffs_zero) * 100), 1),
            "avg_10y_drag_tbill_pct": round(float(np.mean(diffs_tbill) * 100), 1),
            "median_wait_trading_days": int(np.median(wait_days_list)),
        }

    # Pick a concrete real-world example: 2013-01-02 (10-year window) or 1995-01-03
    example_start = "2013-01-02"
    ex_idx = int(np.searchsorted(dates, example_start))
    ex_end = min(ex_idx + horizon, n - 1)
    ex_prices = close[ex_idx : ex_end + 1]
    ex_dates = list(dates[ex_idx : ex_end + 1])
    ex_norm = ex_prices / ex_prices[0] * 10000.0
    # Find when -10% dip from running peak occurred
    pk = ex_prices[0]
    dip10_day = None
    for k in range(1, len(ex_prices)):
        if ex_prices[k] > pk:
            pk = ex_prices[k]
        if ex_prices[k] <= pk * 0.90:
            dip10_day = k
            break

    return {
        "thresholds": summary,
        "concrete_example_2013": {
            "start_date": ex_dates[0],
            "end_date": ex_dates[-1],
            "start_price": round(float(ex_prices[0]), 2),
            "dip10_trigger_date": ex_dates[dip10_day] if dip10_day else None,
            "dip10_trigger_price": round(float(ex_prices[dip10_day]), 2) if dip10_day else None,
            "dip10_wait_days": int(dip10_day) if dip10_day else None,
            "buy_today_final_usd": round(float(ex_norm[-1]), 0),
            "wait_dip10_final_usd": round(
                float(10000.0 * ex_prices[-1] / ex_prices[dip10_day]), 0
            )
            if dip10_day
            else 10000.0,
            "sp500_curve_151": resample_151(ex_norm, ex_dates),
        },
    }


def run_dca_vs_dip_asset(df: pd.DataFrame, name: str, irx_df: pd.DataFrame | None = None) -> dict:
    df = df.copy()
    df["ym"] = df["Date"].dt.to_period("M")
    prices = df["Close"].values
    dates = df["Date"].dt.strftime("%Y-%m-%d").values
    n = len(prices)

    if irx_df is not None:
        merged = pd.merge_asof(
            df[["Date"]],
            irx_df[["Date", "Close"]].rename(columns={"Close": "irx"}),
            on="Date",
            direction="backward",
        )
        irx_ann = merged["irx"].fillna(0.0).values / 100.0
        daily_rf = (1.0 + np.maximum(irx_ann, 0.0)) ** (1.0 / 252.0) - 1.0
    else:
        daily_rf = np.zeros(n)

    is_month_start = (df["ym"] != df["ym"].shift(1)).values
    deposit_days = set(np.where(is_month_start)[0])
    total_invested = len(deposit_days) * 100.0

    # 1. Immediate DCA ($100/mo)
    shares_dca = 0.0
    dca_hist = np.zeros(n)
    for i in range(n):
        if i in deposit_days:
            shares_dca += 100.0 / prices[i]
        dca_hist[i] = shares_dca * prices[i]
    val_dca = float(dca_hist[-1])

    # 2. Buy the Dip (-10%, -20%, -30%) both 0% cash and T-bill cash
    dip_results = {}
    dip_histories = {}
    for dip in [0.10, 0.20, 0.30]:
        for use_rf, rf_label in [(False, "zero_cash"), (True, "tbill_cash")]:
            if use_rf and irx_df is None:
                continue
            cash = 0.0
            shares = 0.0
            peak = prices[0]
            hist = np.zeros(n)
            for i in range(n):
                if use_rf:
                    cash *= 1.0 + daily_rf[i]
                if i in deposit_days:
                    cash += 100.0
                if prices[i] > peak:
                    peak = prices[i]
                if cash > 0 and prices[i] <= peak * (1.0 - dip):
                    shares += cash / prices[i]
                    cash = 0.0
                hist[i] = shares * prices[i] + cash
            key = f"dip_{int(dip*100)}_{rf_label}"
            dip_results[key] = {
                "final_usd": round(float(hist[-1]), 0),
                "vs_dca_pct": round((float(hist[-1]) / val_dca - 1.0) * 100, 1),
            }
            if not use_rf and dip in (0.10, 0.20):
                dip_histories[f"dip_{int(dip*100)}"] = hist

    # 3. Even God (exact trough of every drawdown episode)
    ath = np.maximum.accumulate(prices)
    in_dd = prices < ath
    god_troughs = set()
    i = 0
    while i < n:
        if in_dd[i]:
            j = i
            while j < n and in_dd[j]:
                j += 1
            trough_idx = i + int(np.argmin(prices[i:j]))
            god_troughs.add(trough_idx)
            i = j
        else:
            i += 1

    god_results = {}
    god_hist_zero = np.zeros(n)
    for use_rf, rf_label in [(False, "zero_cash"), (True, "tbill_cash")]:
        if use_rf and irx_df is None:
            continue
        cash = 0.0
        shares = 0.0
        hist = np.zeros(n)
        for i in range(n):
            if use_rf:
                cash *= 1.0 + daily_rf[i]
            if i in deposit_days:
                cash += 100.0
            if i in god_troughs and cash > 0:
                shares += cash / prices[i]
                cash = 0.0
            hist[i] = shares * prices[i] + cash
        god_results[rf_label] = {
            "final_usd": round(float(hist[-1]), 0),
            "vs_dca_pct": round((float(hist[-1]) / val_dca - 1.0) * 100, 1),
        }
        if not use_rf:
            god_hist_zero = hist

    # 4. Rolling 20-year windows (240 months): how often does Even God beat DCA vs Dip-10% beat DCA?
    win_god = 0
    win_dip10 = 0
    win_dip20 = 0
    roll_total = 0
    dep_list = sorted(deposit_days)
    if len(dep_list) > 240:
        for m_start in range(0, len(dep_list) - 240, 3):
            idx0 = dep_list[m_start]
            idx1 = dep_list[m_start + 240]
            sub_p = prices[idx0 : idx1 + 1]
            sub_deps = {d - idx0 for d in dep_list[m_start : m_start + 240]}
            # DCA
            s_dca = sum(100.0 / sub_p[d] for d in sub_deps) * sub_p[-1]
            # Dip 10 & 20
            vals = {}
            for dip in (0.10, 0.20):
                c, s, pk = 0.0, 0.0, sub_p[0]
                for k in range(len(sub_p)):
                    if k in sub_deps:
                        c += 100.0
                    if sub_p[k] > pk:
                        pk = sub_p[k]
                    if c > 0 and sub_p[k] <= pk * (1.0 - dip):
                        s += c / sub_p[k]
                        c = 0.0
                vals[dip] = s * sub_p[-1] + c
            # God
            sub_ath = np.maximum.accumulate(sub_p)
            sub_dd = sub_p < sub_ath
            g_tr = set()
            k = 0
            while k < len(sub_p):
                if sub_dd[k]:
                    j = k
                    while j < len(sub_p) and sub_dd[j]:
                        j += 1
                    g_tr.add(k + int(np.argmin(sub_p[k:j])))
                    k = j
                else:
                    k += 1
            c, s = 0.0, 0.0
            for k in range(len(sub_p)):
                if k in sub_deps:
                    c += 100.0
                if k in g_tr and c > 0:
                    s += c / sub_p[k]
                    c = 0.0
            v_god = s * sub_p[-1] + c
            if v_god > s_dca:
                win_god += 1
            if vals[0.10] > s_dca:
                win_dip10 += 1
            if vals[0.20] > s_dca:
                win_dip20 += 1
            roll_total += 1

    return {
        "name": name,
        "start_date": dates[0],
        "end_date": dates[-1],
        "months": len(deposit_days),
        "total_invested_usd": round(total_invested, 0),
        "dca_final_usd": round(val_dca, 0),
        "god": god_results,
        "dips": dip_results,
        "rolling_20y": {
            "windows": roll_total,
            "god_beats_dca_pct": round((win_god / roll_total) * 100, 1) if roll_total else None,
            "dip10_beats_dca_pct": round((win_dip10 / roll_total) * 100, 1) if roll_total else None,
            "dip20_beats_dca_pct": round((win_dip20 / roll_total) * 100, 1) if roll_total else None,
        },
        "curves_151": {
            "dates": [dates[i] for i in np.round(np.linspace(0, n - 1, 151)).astype(int)],
            "dca": resample_151(dca_hist),
            "dip_10": resample_151(dip_histories["dip_10"]),
            "dip_20": resample_151(dip_histories["dip_20"]),
            "god": resample_151(god_hist_zero),
        },
    }


def run_monte_carlo_phase_map(seed: int = 42) -> dict:
    """
    50,000-path GBM simulation across (mu, sigma) grid:
    Where does Waiting for -10% Dip beat Buying Today over 10 years?
    """
    rng = np.random.default_rng(seed)
    mus = [0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12]
    sigmas = [0.10, 0.15, 0.20, 0.25, 0.35, 0.50]
    n_paths = 1200  # 42 cells * 1200 = 50,400 paths
    n_days = 2520
    dt = 1.0 / 252.0

    grid = []
    for mu in mus:
        row = []
        for sigma in sigmas:
            # Vectorized GBM paths
            drift = (mu - 0.5 * sigma * sigma) * dt
            vol = sigma * np.sqrt(dt)
            shocks = rng.normal(drift, vol, size=(n_paths, n_days))
            log_p = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(shocks, axis=1)], axis=1)
            prices = np.exp(log_p)
            peaks = np.maximum.accumulate(prices, axis=1)
            dd = (prices - peaks) / peaks
            hit_mask = dd <= -0.10
            has_hit = hit_mask.any(axis=1)
            first_hit = np.argmax(hit_mask, axis=1)

            end_p = prices[:, -1]
            r_now = end_p - 1.0
            r_wait = np.zeros(n_paths)
            hit_idx = np.where(has_hit)[0]
            r_wait[hit_idx] = end_p[hit_idx] / prices[hit_idx, first_hit[hit_idx]] - 1.0

            buy_now_win_pct = round(float((r_now >= r_wait).mean() * 100), 1)
            avg_drag_pct = round(float((r_wait - r_now).mean() * 100), 1)
            row.append({
                "mu_pct": int(round(mu * 100)),
                "sigma_pct": int(round(sigma * 100)),
                "buy_today_win_pct": buy_now_win_pct,
                "wait_dip_avg_drag_pct": avg_drag_pct,
            })
        grid.append(row)

    return {
        "total_paths": len(mus) * len(sigmas) * n_paths,
        "mus_pct": [int(m * 100) for m in mus],
        "sigmas_pct": [int(s * 100) for s in sigmas],
        "grid": grid,
    }


def main() -> None:
    sp500 = load_series("sp500.csv")
    irx = load_series("irx.csv")
    nasdaq = load_series("nasdaq.csv")
    gold = load_series("gold.csv")
    btc = load_series("btc.csv")
    nikkei = load_series("nikkei.csv")

    results = {
        "meta": {
            "episode": "ep18-buy-the-dip-paradox",
            "sp500_start": sp500["Date"].iloc[0].strftime("%Y-%m-%d"),
            "sp500_end": sp500["Date"].iloc[-1].strftime("%Y-%m-%d"),
            "sp500_days": int(len(sp500)),
        },
        "sp500_ath_forward": compute_ath_forward_returns(sp500),
        "sp500_lump_sum_wait": compute_lump_sum_wait_for_dip(sp500, irx),
        "dca_vs_dip": {
            "sp500": run_dca_vs_dip_asset(sp500, "S&P 500 (1950-2026)", irx),
            "nasdaq": run_dca_vs_dip_asset(nasdaq, "NASDAQ (1971-2026)", irx),
            "gold": run_dca_vs_dip_asset(gold, "Gold (2000-2026)", irx),
            "btc": run_dca_vs_dip_asset(btc, "Bitcoin (2014-2026)", irx),
            "nikkei": run_dca_vs_dip_asset(nikkei, "Nikkei 225 (1965-2026)", None),
        },
        "monte_carlo_phase_map": run_monte_carlo_phase_map(),
    }

    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved results.json!")
    print("SP500 ATH Forward:", json.dumps(results["sp500_ath_forward"], indent=2))
    print("SP500 Lump Sum 10% dip:", json.dumps(results["sp500_lump_sum_wait"]["thresholds"]["dip_10"], indent=2))
    print("SP500 2013 Example:", json.dumps({k: v for k, v in results["sp500_lump_sum_wait"]["concrete_example_2013"].items() if k != "sp500_curve_151"}, indent=2))
    for k, v in results["dca_vs_dip"].items():
        print(f"DCA {k}: DCA=${v['dca_final_usd']:,.0f}, God(0%)=${v['god']['zero_cash']['final_usd']:,.0f} ({v['god']['zero_cash']['vs_dca_pct']:+.1f}%), Dip10(0%)=${v['dips']['dip_10_zero_cash']['final_usd']:,.0f} ({v['dips']['dip_10_zero_cash']['vs_dca_pct']:+.1f}%), Dip20(0%)=${v['dips']['dip_20_zero_cash']['final_usd']:,.0f} ({v['dips']['dip_20_zero_cash']['vs_dca_pct']:+.1f}%) | 20Y rolling: God beats DCA {v['rolling_20y']['god_beats_dca_pct']}%, Dip10 beats DCA {v['rolling_20y']['dip10_beats_dca_pct']}%")


if __name__ == "__main__":
    main()

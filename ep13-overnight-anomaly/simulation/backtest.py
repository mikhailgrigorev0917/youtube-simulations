"""Backtest the Overnight Anomaly (Buy at Close, Sell at Open) on SPY and 10 S&P 500 stocks."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

EP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = EP_DIR / "data"
STOCKS_DIR = DATA_DIR / "stocks"
CSV_PATH = DATA_DIR / "spy_daily.csv"
OUT_JSON = DATA_DIR / "results.json"

INITIAL_CAPITAL = 10_000.0
TRADING_DAYS_PER_YEAR = 252

STOCK_TICKERS = ["AAPL", "MSFT", "JNJ", "PG", "KO", "XOM", "WMT", "JPM", "DIS", "IBM"]


def compute_metrics(returns: pd.Series, initial_capital: float = INITIAL_CAPITAL) -> dict:
    """Compute CAGR, Sharpe, Max Drawdown, Final Equity, Win Rate for a daily return series."""
    r = returns.dropna()
    n_days = len(r)
    if n_days == 0:
        return {}

    equity = initial_capital * (1.0 + r).cumprod()
    final_equity = float(equity.iloc[-1])
    total_return_pct = (final_equity / initial_capital - 1.0) * 100.0
    years = n_days / TRADING_DAYS_PER_YEAR
    cagr_pct = ((final_equity / initial_capital) ** (1.0 / years) - 1.0) * 100.0

    std = float(r.std(ddof=1))
    ann_vol_pct = std * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
    sharpe = float((r.mean() / std) * np.sqrt(TRADING_DAYS_PER_YEAR)) if std > 0 else 0.0

    rolling_max = equity.cummax()
    drawdown = (equity / rolling_max) - 1.0
    max_dd_pct = float(drawdown.min() * 100.0)

    win_rate_pct = float((r > 0).mean() * 100.0)

    return {
        "n_days": int(n_days),
        "years": round(years, 2),
        "final_equity": round(final_equity, 2),
        "total_return_pct": round(total_return_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "ann_vol_pct": round(ann_vol_pct, 2),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "win_rate_pct": round(win_rate_pct, 2),
    }


def downsample_indices(n: int, target_points: int = 220) -> list[int]:
    """Return evenly spaced indices including first and last point."""
    if n <= target_points:
        return list(range(n))
    idx = np.linspace(0, n - 1, target_points, dtype=int)
    idx[-1] = n - 1
    return sorted(set(idx.tolist()))


def prepare_returns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_index().copy()
    df["prev_close"] = df["Close"].shift(1)
    df = df.dropna(subset=["prev_close"]).copy()

    df["buy_hold"] = (df["Close"] / df["prev_close"]) - 1.0
    df["overnight_0bps"] = (df["Open"] / df["prev_close"]) - 1.0
    df["intraday_0bps"] = (df["Close"] / df["Open"]) - 1.0
    df["overnight_2bps"] = df["overnight_0bps"] - 0.0002
    df["overnight_5bps"] = df["overnight_0bps"] - 0.0005
    df["overnight_10bps"] = df["overnight_0bps"] - 0.0010
    return df


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Missing {CSV_PATH}. Run fetch_data.py first.")

    df = prepare_returns(pd.read_csv(CSV_PATH, parse_dates=["Date"], index_col="Date"))

    strategies = {
        "buy_hold": "Buy & Hold (SPY)",
        "overnight_0bps": "Overnight (0 bps fee)",
        "overnight_2bps": "Overnight (2 bps RT fee)",
        "overnight_5bps": "Overnight (5 bps RT fee)",
        "overnight_10bps": "Overnight (10 bps RT fee)",
        "intraday_0bps": "Intraday Only (Open->Close)",
    }

    overall_metrics = {k: compute_metrics(df[k]) for k in strategies}

    eras = [
        ("1993-2007 (Pre-HFT & Early ETF)", "1993-01-01", "2007-12-31"),
        ("2008-2019 (Post-GFC & QE Era)", "2008-01-01", "2019-12-31"),
        ("2020-Present (Retail, 24h & High Rates)", "2020-01-01", "2030-12-31"),
    ]
    era_metrics = {}
    for label, start, end in eras:
        sub = df.loc[start:end]
        era_metrics[label] = {k: compute_metrics(sub[k]) for k in strategies}

    # Cross-section of 10 stable S&P 500 stocks
    stock_comparison = []
    for ticker in STOCK_TICKERS:
        p = STOCKS_DIR / f"{ticker}.csv"
        if not p.exists():
            continue
        sdf = prepare_returns(pd.read_csv(p, parse_dates=["Date"], index_col="Date"))
        bh = compute_metrics(sdf["buy_hold"])
        on0 = compute_metrics(sdf["overnight_0bps"])
        on2 = compute_metrics(sdf["overnight_2bps"])
        intra = compute_metrics(sdf["intraday_0bps"])

        # Era decay on individual stock: pre-2008 vs 2020+
        on0_pre08 = compute_metrics(sdf.loc["1993-01-01":"2007-12-31"]["overnight_0bps"])
        on0_post20 = compute_metrics(sdf.loc["2020-01-01":"2030-12-31"]["overnight_0bps"])

        stock_comparison.append({
            "ticker": ticker,
            "buy_hold_cagr": bh["cagr_pct"],
            "buy_hold_sharpe": bh["sharpe_ratio"],
            "overnight_0bps_cagr": on0["cagr_pct"],
            "overnight_0bps_sharpe": on0["sharpe_ratio"],
            "overnight_2bps_cagr": on2["cagr_pct"],
            "overnight_2bps_sharpe": on2["sharpe_ratio"],
            "intraday_cagr": intra["cagr_pct"],
            "intraday_sharpe": intra["sharpe_ratio"],
            "pre2008_overnight_sharpe": on0_pre08["sharpe_ratio"],
            "post2020_overnight_sharpe": on0_post20["sharpe_ratio"],
        })

    # Rolling 2-Year (504 trading days) Sharpe Ratio
    window = 504
    rolling_sharpe = pd.DataFrame(index=df.index)
    for k in ["buy_hold", "overnight_0bps", "overnight_2bps", "overnight_5bps", "intraday_0bps"]:
        r = df[k]
        rolling_sharpe[k] = (r.rolling(window).mean() / r.rolling(window).std(ddof=1)) * np.sqrt(TRADING_DAYS_PER_YEAR)

    equities = pd.DataFrame(index=df.index)
    for k in strategies:
        equities[k] = INITIAL_CAPITAL * (1.0 + df[k]).cumprod()

    sample_idx = downsample_indices(len(df), 220)
    equity_series = []
    for i in sample_idx:
        dt = df.index[i].strftime("%Y-%m-%d")
        row = {"date": dt}
        for k in strategies:
            row[k] = round(float(equities[k].iloc[i]), 2)
        equity_series.append(row)

    valid_rs = rolling_sharpe.dropna()
    rs_idx = downsample_indices(len(valid_rs), 200)
    rolling_sharpe_series = []
    for i in rs_idx:
        dt = valid_rs.index[i].strftime("%Y-%m-%d")
        row = {"date": dt}
        for k in valid_rs.columns:
            row[k] = round(float(valid_rs[k].iloc[i]), 3)
        rolling_sharpe_series.append(row)

    micro = df.loc["2024-10-01":"2024-10-30"]
    micro_window = [
        {
            "date": idx.strftime("%Y-%m-%d"),
            "prev_close": round(float(r["prev_close"]), 2),
            "open": round(float(r["Open"]), 2),
            "close": round(float(r["Close"]), 2),
            "overnight_pct": round(float(r["overnight_0bps"] * 100), 3),
            "intraday_pct": round(float(r["intraday_0bps"] * 100), 3),
        }
        for idx, r in micro.iterrows()
    ]

    output = {
        "meta": {
            "ticker": "SPY",
            "start_date": df.index.min().strftime("%Y-%m-%d"),
            "end_date": df.index.max().strftime("%Y-%m-%d"),
            "trading_days": int(len(df)),
            "initial_capital": INITIAL_CAPITAL,
            "risk_free_rate_assumed": 0.0,
            "rolling_window_days": window,
        },
        "overall": overall_metrics,
        "eras": era_metrics,
        "stock_comparison": stock_comparison,
        "equity_series": equity_series,
        "rolling_sharpe_series": rolling_sharpe_series,
        "micro_window": micro_window,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("\n=== S&P 500 CONSTITUENTS OVERNIGHT COMPARISON (1993-2026) ===")
    print(f"{'Ticker':6s} | {'B&H CAGR':8s} | {'ON 0bps':8s} | {'ON 2bps':8s} | {'Intraday':8s} | {'Pre08 Sh':8s} | {'2020+ Sh':8s}")
    for s in stock_comparison:
        print(
            f"{s['ticker']:6s} | {s['buy_hold_cagr']:7.2f}% | {s['overnight_0bps_cagr']:7.2f}% | "
            f"{s['overnight_2bps_cagr']:7.2f}% | {s['intraday_cagr']:7.2f}% | "
            f"{s['pre2008_overnight_sharpe']:8.3f} | {s['post2020_overnight_sharpe']:8.3f}"
        )


if __name__ == "__main__":
    main()

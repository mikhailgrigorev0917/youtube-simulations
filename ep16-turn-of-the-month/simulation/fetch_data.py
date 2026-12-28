"""Fetch and cache real Yahoo Finance OHLC daily & intraday data for Episode 16 (Turn-of-the-Month Effect)."""

from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd
import yfinance as yf

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

EP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = EP_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DAILY_TICKERS: dict[str, tuple[str, str]] = {
    "sp500": ("^GSPC", "1950-01-01"),
    "irx": ("^IRX", "1960-01-01"),
    "spy": ("SPY", "1993-01-01"),
    "rut": ("^RUT", "1987-01-01"),
    "iwm": ("IWM", "2000-01-01"),
    "nasdaq": ("^IXIC", "1971-01-01"),
    "nikkei": ("^N225", "1965-01-01"),
    "dax": ("^GDAXI", "1987-01-01"),
    "ftse": ("^FTSE", "1984-01-01"),
    "tlt": ("TLT", "2002-01-01"),
    "gold": ("GC=F", "2000-01-01"),
    "btc": ("BTC-USD", "2014-01-01"),
}

INTRADAY_TICKERS: dict[str, str] = {
    "spy": "SPY",
    "iwm": "IWM",
    "tlt": "TLT",
}


def download_single_ohlc(label: str, ticker: str, out_csv: Path, **yf_kwargs) -> None:
    """Download, flatten, sanitize positive OHLC bars, and cache to CSV."""
    print(f"Downloading {label} ({ticker})...", flush=True)
    df = yf.download(ticker, progress=False, auto_adjust=True, **yf_kwargs)
    if df.empty:
        raise RuntimeError(f"Empty Yahoo Finance download for {label} ({ticker})")
    if isinstance(df.columns, pd.MultiIndex):
        df = df.droplevel(1, axis=1)
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[cols].dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
    # Guard against 0 or negative bars in historical feeds (^IRX can be near 0 so allow >= 0 for irx)
    if label.lower().startswith("irx"):
        df = df[df["Close"] >= 0]
    else:
        df = df[(df["Open"] > 0) & (df["High"] > 0) & (df["Low"] > 0) & (df["Close"] > 0)]
    if df.empty:
        raise RuntimeError(f"No valid positive bars left for {label} ({ticker})")
    df.index.name = "Date"
    df.to_csv(out_csv)
    print(
        f"  Saved {len(df):6d} bars ({str(df.index.min())[:16]} -> {str(df.index.max())[:16]}) -> {out_csv.name}",
        flush=True,
    )


def main() -> None:
    daily_dir = DATA_DIR / "daily"
    intraday_dir = DATA_DIR / "intraday"
    daily_dir.mkdir(parents=True, exist_ok=True)
    intraday_dir.mkdir(parents=True, exist_ok=True)

    total_steps = len(DAILY_TICKERS) + len(INTRADAY_TICKERS)
    step = 0

    for label, (sym, start_date) in DAILY_TICKERS.items():
        step += 1
        print(f"[{step}/{total_steps}] Daily {label}", flush=True)
        download_single_ohlc(
            label,
            sym,
            daily_dir / f"{label}.csv",
            start=start_date,
            interval="1d",
        )

    for label, sym in INTRADAY_TICKERS.items():
        step += 1
        print(f"[{step}/{total_steps}] Intraday 1h {label}", flush=True)
        download_single_ohlc(
            f"{label}_1h",
            sym,
            intraday_dir / f"{label}_1h.csv",
            period="730d",
            interval="1h",
        )

    print("All Episode 16 Yahoo Finance datasets cached successfully.", flush=True)


if __name__ == "__main__":
    main()

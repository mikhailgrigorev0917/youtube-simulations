"""Fetch and cache real Yahoo Finance OHLC daily & intraday data for Episode 15 (Turtle Breakout Decay)."""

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

LONG_TICKERS = {
    "SP500": "^GSPC",
    "DXY": "DX-Y.NYB",
}

UNIVERSE_TICKERS = {
    "SPY": "SPY",
    "GOLD": "GC=F",
    "OIL": "CL=F",
    "COPPER": "HG=F",
    "CORN": "ZC=F",
    "WHEAT": "ZW=F",
    "TLT": "TLT",
    "EURUSD": "EURUSD=X",
    "BTC": "BTC-USD",
}

INTRADAY_TICKERS = {
    "SPY": "SPY",
    "GOLD": "GC=F",
    "OIL": "CL=F",
    "BTC": "BTC-USD",
}


def download_single_ohlc(label: str, ticker: str, out_csv: Path, **yf_kwargs) -> None:
    print(f"Downloading {label} ({ticker})...", flush=True)
    df = yf.download(ticker, progress=False, auto_adjust=True, **yf_kwargs)
    if df.empty:
        raise RuntimeError(f"Empty Yahoo Finance download for {label} ({ticker})")
    if isinstance(df.columns, pd.MultiIndex):
        df = df.droplevel(1, axis=1)
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[cols].dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
    # Guard against occasional corrupted 0 or negative bars in historical futures
    df = df[(df["Open"] > 0) & (df["High"] > 0) & (df["Low"] > 0) & (df["Close"] > 0)]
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

    for label, sym in LONG_TICKERS.items():
        download_single_ohlc(
            f"{label} Daily (1980-Present)",
            sym,
            daily_dir / f"{label.lower()}.csv",
            start="1980-01-01",
            interval="1d",
        )

    for label, sym in UNIVERSE_TICKERS.items():
        download_single_ohlc(
            f"{label} Daily (2000-Present)",
            sym,
            daily_dir / f"{label.lower()}.csv",
            start="2000-01-01",
            interval="1d",
        )

    for label, sym in INTRADAY_TICKERS.items():
        download_single_ohlc(
            f"{label} 5m (60d)",
            sym,
            intraday_dir / f"{label.lower()}_5m.csv",
            period="60d",
            interval="5m",
        )
        download_single_ohlc(
            f"{label} 1h (730d)",
            sym,
            intraday_dir / f"{label.lower()}_1h.csv",
            period="730d",
            interval="1h",
        )

    print("All Episode 15 Yahoo Finance datasets cached successfully.", flush=True)


if __name__ == "__main__":
    main()

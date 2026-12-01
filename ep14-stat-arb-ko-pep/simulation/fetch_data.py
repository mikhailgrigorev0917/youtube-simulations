"""Fetch and cache real Yahoo Finance daily, 1m, 5m, and 1h data for KO, PEP, and 5 Consumer Staples peers."""

from pathlib import Path
import sys
import pandas as pd
import yfinance as yf

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

EP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = EP_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

TICKERS = ["KO", "PEP", "PG", "CL", "KMB", "GIS", "HSY"]


def extract_close_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Safely extract adjusted Close prices for all tickers with a synchronized index."""
    if df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        closes = df["Close"].copy()
    else:
        closes = df[["Close"]].copy()
    closes = closes.reindex(columns=TICKERS).dropna(how="any").sort_index()
    closes.index.name = "Date"
    return closes


def download_and_save(name: str, out_csv: Path, **yf_kwargs) -> None:
    print(f"Downloading {name} for {TICKERS}...", flush=True)
    raw = yf.download(TICKERS, progress=False, auto_adjust=True, **yf_kwargs)
    closes = extract_close_matrix(raw)
    if closes.empty:
        raise RuntimeError(f"Empty download for {name}")
    closes.to_csv(out_csv)
    print(
        f"  Saved {len(closes):6d} synchronized bars "
        f"({closes.index.min()} -> {closes.index.max()}) -> {out_csv.name}",
        flush=True,
    )


def main() -> None:
    download_and_save("Daily (1980-Present)", DATA_DIR / "staples_daily.csv", start="1980-04-01")
    download_and_save("1m Intraday (7d)", DATA_DIR / "staples_1m.csv", period="7d", interval="1m")
    download_and_save("5m Intraday (60d)", DATA_DIR / "staples_5m.csv", period="60d", interval="5m")
    download_and_save("1h Intraday (730d)", DATA_DIR / "staples_1h.csv", period="730d", interval="1h")
    print("All datasets cached successfully.", flush=True)


if __name__ == "__main__":
    main()

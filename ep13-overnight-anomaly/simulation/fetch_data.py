"""Fetch and cache real historical Open/Close data for SPY and 10 S&P 500 constituents."""

from pathlib import Path
import yfinance as yf
import pandas as pd

EP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = EP_DIR / "data"
STOCKS_DIR = DATA_DIR / "stocks"
DATA_DIR.mkdir(parents=True, exist_ok=True)
STOCKS_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "1993-01-29"

TICKERS = [
    "SPY",   # S&P 500 ETF Benchmark
    "AAPL",  # Apple
    "MSFT",  # Microsoft
    "JNJ",   # Johnson & Johnson
    "PG",    # Procter & Gamble
    "KO",    # Coca-Cola
    "XOM",   # ExxonMobil
    "WMT",   # Walmart
    "JPM",   # JPMorgan Chase
    "DIS",   # Walt Disney
    "IBM",   # IBM
]


def download_ticker(ticker: str) -> pd.DataFrame:
    df = yf.download(ticker, start=START_DATE, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.index.name = "Date"
    return df


def main() -> None:
    print(f"Downloading {len(TICKERS)} tickers from Yahoo Finance (start={START_DATE}, auto_adjust=True)...")
    for ticker in TICKERS:
        df = download_ticker(ticker)
        out_path = DATA_DIR / "spy_daily.csv" if ticker == "SPY" else STOCKS_DIR / f"{ticker}.csv"
        df.to_csv(out_path)
        print(f"  {ticker:5s}: {len(df):5d} days ({df.index.min().date()} -> {df.index.max().date()})")


if __name__ == "__main__":
    main()

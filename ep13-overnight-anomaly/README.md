# Episode 13: The Sleeping Trader — Why Buying at 4 PM & Selling at 9:30 AM Stopped Working (`ep13-overnight-anomaly`)

**YouTube Video:** https://youtu.be/gBPOOWuHyC0

33.8-year empirical Yahoo Finance backtest (`1993-02-01` to `2026-11-20`, `8,511` trading days) decomposing **SPY** and **10 blue-chip equities** (`AAPL`, `MSFT`, `JNJ`, `PG`, `KO`, `XOM`, `WMT`, `JPM`, `DIS`, `IBM`) into **overnight close-to-open** vs. **intraday open-to-close** returns.

## Key Empirical Findings (`data/results.json`)

- **SPY Full-Sample (`1993–2026`, `$10,000` start):**
  - **Overnight (`0 bps`):** grows to **`$255,044.91`** (`10.06%` CAGR, `0.961` Sharpe, `-32.79%` MaxDD).
  - **Daylight Intraday (`0 bps`):** grows to only **`$11,324.38`** (`0.37%` CAGR, `0.100` Sharpe, `-68.49%` MaxDD).
  - **Friction Cliff (`504` trades/year):** just `2 bps`/side shrinks ending equity to **`$46,510.54`** (`0.484` Sharpe); **`5 bps`/side loses `-63.80%`** (`$3,619.73`, `-0.231` Sharpe); **`10 bps`/side loses `-99.49%`** (`$51.26`).
- **Blue-Chip Highlight (`AAPL`):** **`21.75%` CAGR overnight** (`0.908` Sharpe) vs. **`0.13%` CAGR daylight** — yet post-2020 `24/5` overnight arbitrage compressed `AAPL` overnight Sharpe down to **`-0.038`** (`pre-2008: 1.070`).

## Quick Start

```bash
# Fetch real Yahoo Finance OHLCV CSVs into data/
python simulation/fetch_data.py

# Run 33-year overnight vs intraday backtest (writes data/results.json)
python simulation/backtest.py
```

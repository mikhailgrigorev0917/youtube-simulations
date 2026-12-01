# Episode 14: The Broken Pair — Why Coca-Cola vs. Pepsi StatArb Stopped Working (`ep14-stat-arb-ko-pep`)

**YouTube Video:** https://youtu.be/1a3a2Vp24iI

Full empirical study across **46 years of real Yahoo Finance data** (`1981–2026`, `11,566` trading days) plus intraday `1m` (`2,624` bars), `5m` (`4,658` bars), and `1h` (`5,085` bars) datasets across 7 Consumer Staples giants (`KO`, `PEP`, `PG`, `CL`, `KMB`, `GIS`, `HSY`).

## Key Verified Empirical Results (`data/results.json`)

- **Coca-Cola (`KO`) vs. Pepsi (`PEP`), Lookback 60 / Entry 2.0σ / Exit 0.5σ (`2 bps` + `0.5%` short borrow):**
  - `1981–2002` Golden Era: **`+6.93%` CAGR**, `0.76` Sharpe (`$10,000 -> $43,763`); gained **`+9.94%`** during the 2008 crash.
  - `2015–2026` Modern Era: **`-2.46%` net CAGR** (`-0.427` Sharpe); suffered a **`-30.49%` Max Drawdown** (`2016-01-29` peak to `2026-10-15` trough), **`10.8` straight years underwater**, with **`-22.74%`** lost during `2025–2026`.
  - Structural Break: Daily return correlation **climbed** from `50.4%` (`1981–2002`) to **`71.4%`** (`2015–2026`), yet OU cointegration half-life broke to **∞** (`DF t = +0.27`). Neither a hard `|Z| > 3.5` stop-loss (`-0.96%/yr`) nor rolling OLS beta hedging (`-2.29%/yr`) rescues `2015–2026`.
- **Single Stock vs. 6-Peer Basket Ladder (`2 bps` + `0.5%` borrow):**
  - `KO` vs `PEP` (`60d`): `-30.49%` MaxDD (`10.8` yrs underwater) -> **`KO` vs `6 Peers` (`60d`) cuts MaxDD in half to `-15.22%`** (though `HSY` vs `6 Peers` suffers `-67.60%` MaxDD at `20d`).
  - Full **7-Stock Peer Basket** (`20/1.5/0.25`): `1981–2002` Sharpe **`1.974`** (`-4.81%` unlevered DD at `0 bps`); `2015–2026` net Sharpe **`0.262`** (`-0.070` at `5 bps`). When vol-targeted to `10%` AnnVol (`3.19×` leverage), the 7-basket still hits **`-18.19%` MaxDD** and spends **`6.0` years underwater**.
- **Intraday Microscope (`Lag-1` vs `Lag-2` Execution Delay & Spread Wall):**
  - `1m` Basket (`2,624` bars, `lb=30`, `0 bps`): prints **`+1.15%`** (`Ann. Sharpe 13.46`) — adding a 1-bar execution delay (`0bps_lag2`) collapses it to **`-0.06%`** (`Ann. Sharpe -0.76`, bid-ask bounce mirage).
  - `5m` Basket (`4,658` bars, `lb=30`): **`+0.92%` at `0bps_lag2`** (`Ann. Sharpe 1.11`), then flips to **`-2.86%`** (`Ann. Sharpe -3.52`) at `1 bps` (`0.01%`/side) spread.
  - `1h` Basket (`5,085` bars): `-0.06%` at `0 bps` (`-1.14%` at `lag-2`).

## Quick Start

```bash
# Download fresh daily & intraday Yahoo Finance CSVs into data/
python simulation/fetch_data.py

# Run 46-year + intraday statistical arbitrage backtests (writes data/results.json)
python simulation/backtest.py

# Run causal anti-lookahead & data integrity unit tests
pytest simulation/tests/test_stat_arb.py -v
```

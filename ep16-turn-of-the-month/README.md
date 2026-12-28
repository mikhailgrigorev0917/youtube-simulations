# Episode 16: The Paycheck Migration — Why the Turn-of-the-Month Effect Stopped Working (`ep16-turn-of-the-month`)

Full empirical study across **77 years of real Yahoo Finance data** (`^GSPC` `1950–2026`, `19,353` daily bars, `924` calendar months), dividend-adjusted `SPY` (`1993–2026`) + 3-month T-Bill yield (`^IRX`), global equity indices (`^RUT`, `IWM`, `^N225`, `^GDAXI`, `^FTSE`, `BTC-USD`), 24 years of `TLT` Treasury bond flows (`2002–2026`), and `1h` intraday bars (`SPY`, `IWM`, `TLT`, `5,075` bars each).

## Key Verified Empirical Results (`data/results.json`)

- **77-Year S&P 500 Migration (`^GSPC`, `1950–2026`, `10%` Target Volatility, `0 bps`):**
  - `1950–1987` (Pre-Publication, before Lakonishok & Smidt 1988): Classic 4-day Turn-of-the-Month (`Day -1, +1, +2, +3`) captured **`91.2%`** of all market log returns (`+11.82%` CAGR, `1.17` Sharpe, `t = +7.28`, `p < 0.0001`), while the pre-window Front-Run (`Day -5..-2`) was dead noise (`-0.70%` CAGR, `t = -0.12`, `p = 0.903`).
  - `1988–2005` (Post-Paper Transition): Classic 4-day TOM fell to **`64.3%`** share (`+8.32%` CAGR, `0.85` Sharpe), while Front-Run awakened to **`+4.39%`** (`0.48` Sharpe, `t = +2.03`, `p = 0.042`).
  - `2006–2026` (Algo Front-Running Era): Classic 4-day TOM collapsed to **`24.5%`** share (`+2.51%` CAGR, `0.30` Sharpe, `t = +1.36`, `p = 0.172`; vs. Rest of Month `p = 0.791`), overtaken by **Front-Run (`Day -5..-2`)** at **`+5.55%` CAGR** (`0.59` Sharpe, `t = +2.70`, `p = 0.0068`, **`53.1%`** share).
- **Dividend-Adjusted Total Return + T-Bills (`SPY`, `1993–2026`, `auto_adjust=True`, `^IRX` Cash):**
  - `SPY` Buy & Hold: **`+10.63%` CAGR** (`0.64` Sharpe, `-55.2%` MaxDD, `$10,000 -> $305,020`).
  - `TOM4 + T-Bills (2 bps)`: **`+5.19%` CAGR** (`0.68` Sharpe, `-18.0%` MaxDD, `$10,000 -> $55,438`).
  - `TOM5 + T-Bills (2 bps)`: **`+6.29%` CAGR** (`0.73` Sharpe, `$78,814`); `Front-Run + T-Bills (2 bps)`: **`+5.62%` CAGR** (`0.73` Sharpe, `-11.7%` MaxDD, `$63,571`).
- **7-Market Global Confirmation & Small-Cap Proof:**
  - `IWM` (`2000–2026`, `2 bps`): Classic 4-day TOM crawled to **`+1.04%` CAGR** (`0.15` Sharpe, `$13,156`), while Front-Run (`Day -5..-2`) compounded **`+6.72%` CAGR** (`0.71` Sharpe, `$56,127`, `2000–2026` `t = +3.90`, `p = 0.0001`).
  - Across every major index (`^GSPC`, `^RUT`, `IWM`, `^N225`, `^GDAXI`, `^FTSE`, `BTC-USD`), **`Day -1` flipped negative** in the modern era (`-4.9`, `-13.9`, `-16.2`, `-4.2`, `-12.1`, `-18.6`, `-24.1 bps`).
- **Strictly Causal 60/40 Pension Rebalancing (`SPY` vs. `TLT`, `2002–2026`, `292` Months):**
  - Observing MTD `SPY - TLT` strictly through `Day -2` Close: when Stocks beat Bonds (`172` months), `Day -1` `SPY` averages **`-23.1 bps`** (`37.8%` win rate) while `TLT` gains **`+22.1 bps`**. When Bonds beat Stocks (`120` months), `Day -1` `SPY` jumps **`+23.8 bps`** (`57.5%` win rate).
  - Causal spread: **`+46.9 bps`** (`t = +3.84`, `p = 0.0001`, Pearson `r = -0.236`). Trading ONLY `Day -1` (`2 bps`) earns **`+73.7%`** (`0.686` Sharpe, `57.9%` win rate, `t = +3.81`) vs. **`-21.5%`** blind `Day -1` long.
- **Bond Duration Extension Mirror (`TLT`, `2002–2026`) & Intraday Microscope:**
  - `TLT` gains `+12.0 bps` (`Day -2`) and **`+18.0 bps`** (`Day -1`, `t = +3.67`), then drops **`-15.4 bps`** on `Day +3` (`t = -2.88`). Long `(-2,-1)` / Short `(+1..+3)` at `2 bps` returned **`+230.8%`** (`+5.04%` CAGR, `0.732` Sharpe), decaying from `1.283` (`2002–2012`) to `0.319` (`2013–2026`).
  - Overnight vs. Intraday (`IWM`): **`99%`** of `Day +1` gains (`+17.04` of `+17.17 bps`) occur overnight (`Close -> Open`); `TLT 1h` drops **`-24.7 bps`** in the `9:30 AM` opening bar on `Day +1` (`lag-1` captures `+0.48%` at 0 bps vs `lag-2` `-5.48%`).

## Quick Start

```bash
python episodes/ep16-turn-of-the-month/simulation/fetch_data.py
python episodes/ep16-turn-of-the-month/simulation/backtest.py
pytest episodes/ep16-turn-of-the-month/simulation/tests/test_tom.py -v
```

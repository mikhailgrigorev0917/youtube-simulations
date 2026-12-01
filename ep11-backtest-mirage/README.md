# Episode 11: The Backtest Mirage — Why 99% of "Winning" Trading Strategies Are Pure Noise (`ep11-backtest-mirage`)

**YouTube Video:** https://youtu.be/GTpgErKqjBk

Quantitative simulation accompanying Episode 11 on multiple-testing bias, False Discovery Rate inflation, parameter overfitting, and **Bailey & López de Prado's Deflated Sharpe Ratio**.

## Key Mathematical & Empirical Results (`data/results.json`)

- **Experiment 1 — 1,000 Coin-Flipping Monkey Bots (`252` In-Sample days -> `252` Out-of-Sample days):**
  - Every bot makes zero-skill coin-flip trades ($\mu = 0, \sigma = 18\%$), yet **Bot #299** achieves an In-Sample Sharpe Ratio of **`3.31`** (`+78.8%`) before crashing **`-30.2%`** (`SR = -1.97`) Out-of-Sample.
- **Experiment 2 — 1,000-Hypothesis Base-Rate Matrix (`p < 0.05` screen):**
  - With `1%` true strategies and `99%` noise, **`81.2%`** (`39 / 48`) of "statistically significant" backtests are false discoveries.
- **Experiment 3 — Parameter Overfitting Sweep (`d = 1..5` rules):**
  - In-Sample Sharpe inflates from **`0.37 -> 2.00`**, while Out-of-Sample Sharpe deteriorates from **`-0.11 -> -0.33`**.
- **Experiment 4 — 1,000-World Out-of-Sample Tournament (`$1,000` start, `252` days):**
  - `5-Param Overfit Guru`: `$827.72` median (`31.6%` ruin) vs. `Deflated-Sharpe Quant`: **`$1,139.00`** median (**`+13.9%`**, `0.0%` ruin).

## Quick Start

```bash
# Reproduce simulations and write data/results.json
python simulation/sim.py

# Run unit tests
pytest simulation/tests/test_simulation.py -v
```

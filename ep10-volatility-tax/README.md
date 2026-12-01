# Episode 10: The Volatility Tax — Why a +5% Edge Bankrupts 86% of Traders (`ep10-volatility-tax`)

**YouTube Video:** https://youtu.be/2ajNr3-omPQ

Python Monte Carlo simulation demonstrating **ergodicity breaking**, **volatility drag**, and the **Kelly Criterion** across 100,000 simulated betting paths.

## Key Empirical Results (`data/results.json`)

- **Ensemble Expected Value vs. Time-Average Growth (100,000 traders × 100 flips, `+50% / -40%` coin flip, `$1,000` start):**
  - Theoretical ensemble EV per flip: **`+5.0%`** (ensemble mean after 100 flips: **`$74,294.83`** empirical / `$131,501.26` theoretical).
  - Time-average geometric growth rate: **`-5.132%` per flip** ($\sqrt{1.5 \times 0.6} - 1$).
  - Empirical median wealth after 100 flips: **`$5.15`** — **`86.33%`** of all traders lose money (`53.85%` fall below `$10`, `38.19%` fall below `$1`), while the top `10` luckiest traders hold **`40.38%`** of total wealth.
- **Kelly Criterion Sweep (`10,000` traders × 100 flips):**
  - Optimal Kelly fraction: **`0.25`** (`+0.621%` log growth per flip).
  - Zero-growth ruin cliff: **`0.501`**, beyond which compounding flips negative despite positive arithmetic expectation.

## Quick Start

```bash
python simulation/sim.py
```

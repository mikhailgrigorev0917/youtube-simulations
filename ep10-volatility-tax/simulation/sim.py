#!/usr/bin/env python3
"""
episodes/ep10-volatility-tax/simulation/sim.py
Generates verified empirical simulation data (`data/results.json`) for Episode 10:
The Volatility Tax (Ergodicity Breaking, Kelly Criterion, and Leveraged Volatility Drag).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import statistics

ROOT_EP = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT_EP / "data" / "results.json"


def run_simulations(seed: int = 42) -> dict:
    rng = random.Random(seed)
    n_traders = 100_000
    n_flips = 100
    start_capital = 1000.0

    # 1. Full-bet (+50% / -40%) Ergodicity Experiment
    final_wealths: list[float] = []
    for _ in range(n_traders):
        w = start_capital
        for _ in range(n_flips):
            if rng.random() < 0.5:
                w *= 1.5
            else:
                w *= 0.6
        final_wealths.append(w)

    final_wealths.sort()
    mean_wealth = statistics.mean(final_wealths)
    median_wealth = statistics.median(final_wealths)
    pct_losing = sum(1 for w in final_wealths if w < start_capital) / n_traders * 100.0
    pct_ruined_10 = sum(1 for w in final_wealths if w < 10.0) / n_traders * 100.0
    pct_ruined_1 = sum(1 for w in final_wealths if w < 1.0) / n_traders * 100.0
    max_wealth = final_wealths[-1]
    top_10_share = sum(final_wealths[-10:]) / sum(final_wealths) * 100.0

    # 2. Kelly Sweep (f = 5%, 10%, 25%, 50%, 75%, 100%) across 10,000 traders x 100 flips
    kelly_sweep = []
    for f in [0.05, 0.10, 0.25, 0.50, 0.75, 1.00]:
        sweep_wealths = []
        for _ in range(10_000):
            w = start_capital
            for _ in range(n_flips):
                if rng.random() < 0.5:
                    w *= (1.0 + 0.5 * f)
                else:
                    w *= (1.0 - 0.4 * f)
            sweep_wealths.append(w)
        g_rate = 0.5 * math.log(1.0 + 0.5 * f) + 0.5 * math.log(1.0 - 0.4 * f)
        kelly_sweep.append({
            "fraction": f,
            "theoretical_log_growth_per_flip": round(g_rate, 6),
            "theoretical_pct_per_flip": round((math.exp(g_rate) - 1.0) * 100.0, 3),
            "median_final_wealth": round(statistics.median(sweep_wealths), 2),
            "mean_final_wealth": round(statistics.mean(sweep_wealths), 2),
        })

    # Find zero-crossing fraction (Kelly cliff) where g(f) = 0 for f > 0
    cliff_f = 0.25
    for step in range(250, 1000):
        f_test = step / 1000.0
        g_test = 0.5 * math.log(1.0 + 0.5 * f_test) + 0.5 * math.log(1.0 - 0.4 * f_test)
        if g_test <= 0:
            cliff_f = f_test
            break

    # 3. Sideways 3x Leverage Volatility Drag (20 cycles of +10% / -9.0909%)
    w_1x = start_capital
    w_3x = start_capital
    up = 0.10
    down = 1.0 - (1.0 / (1.0 + up))  # 0.090909...
    for _ in range(20):
        w_1x = w_1x * (1.0 + up) * (1.0 - down)
        w_3x = w_3x * (1.0 + 3.0 * up) * (1.0 - 3.0 * down)

    results = {
        "ergodicity_experiment": {
            "n_traders": n_traders,
            "n_flips": n_flips,
            "start_capital": start_capital,
            "theoretical_ensemble_ev_per_flip_pct": 5.0,
            "theoretical_ensemble_mean_100_flips": round(start_capital * (1.05 ** n_flips), 2),
            "theoretical_time_growth_per_flip_pct": round((math.sqrt(1.5 * 0.6) - 1.0) * 100.0, 3),
            "empirical_mean_wealth": round(mean_wealth, 2),
            "empirical_median_wealth": round(median_wealth, 4),
            "pct_traders_below_start": round(pct_losing, 2),
            "pct_traders_below_10_dollars": round(pct_ruined_10, 2),
            "pct_traders_below_1_dollar": round(pct_ruined_1, 2),
            "max_lucky_trader_wealth": round(max_wealth, 2),
            "top_10_traders_share_of_total_wealth_pct": round(top_10_share, 2),
        },
        "kelly_criterion": {
            "optimal_fraction": 0.25,
            "zero_growth_cliff_fraction": round(cliff_f, 3),
            "sweep": kelly_sweep,
        },
        "leverage_drag_sideways_20_cycles": {
            "start_capital": start_capital,
            "index_1x_final": round(w_1x, 2),
            "leveraged_3x_final": round(w_3x, 2),
            "leveraged_3x_loss_pct": round((1.0 - w_3x / start_capital) * 100.0, 2),
        },
    }

    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    DATA_FILE.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    res = run_simulations()
    print(json.dumps(res, indent=2))

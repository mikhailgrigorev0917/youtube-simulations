#!/usr/bin/env python3
"""Run all MIT 18.S096 simulations and write data/results.json."""

from __future__ import annotations

import json
from pathlib import Path

from simulator import run_all_simulations

EP_DIR = Path(__file__).resolve().parent.parent
OUT_PATH = EP_DIR / "data" / "results.json"


def main() -> None:
    results = run_all_simulations(seed=42)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    m1 = results["module1_var_collapse"]["metrics"]
    m2 = results["module2_markowitz_crisis"]
    m3_ito = results["module3_ito_and_bs"]["ito_volatility_tax"]["summary"]
    m3_bs = results["module3_ito_and_bs"]["black_scholes_delta_hedge"]

    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")
    print("\n--- MODULE 1: VaR & Fat Tails ---")
    print(f"99% 1d VaR (1x): {m1['var_99_1d_return_pct']}% (${m1['var_99_1d_dollars_1x']:,.0f})")
    print(f"Gaussian: breaches={m1['gaussian']['avg_var_breaches_10y']}, CVaR={m1['gaussian']['cvar_99_1d_pct']}%, 3x ruin={m1['gaussian']['ruin_rate_3x_pct']}%")
    print(f"Fat-Tail: breaches={m1['fat_tail']['avg_var_breaches_10y']}, CVaR={m1['fat_tail']['cvar_99_1d_pct']}%, 3x ruin={m1['fat_tail']['ruin_rate_3x_pct']}%")

    print("\n--- MODULE 2: Markowitz & Crisis Correlation Collapse ---")
    for name in ("max_sharpe", "equal_weight", "risk_parity"):
        p = m2["portfolios"][name]
        print(f"{name:12s}: norm Sharpe={p['normal']['sharpe']} | crisis Sharpe={p['crisis']['sharpe']} | MC med DD={p['mc_stress']['median_crisis_max_dd_pct']}% | med ret={p['mc_stress']['median_crisis_return_pct']}%")

    print("\n--- MODULE 3A: Itô Volatility Tax (10y, mu=0%) ---")
    for k, v in m3_ito.items():
        print(f"{k}: med={v['empirical_median_10y']} (theory {v['theoretical_median_10y']}), mean={v['empirical_mean_10y']}")

    print("\n--- MODULE 3B: Black-Scholes Dynamic Delta Hedge ---")
    print(f"BS Price: ${m3_bs['theoretical_bs_price']:.2f}")
    print(f"Bull (+40%): mean rep=${m3_bs['bull_zero_cost']['mean_replication_cost']:.2f} (std ${m3_bs['bull_zero_cost']['std_replication_cost']:.2f}, naive payoff ${m3_bs['bull_zero_cost']['mean_naive_discounted_payoff']:.2f})")
    print(f"Bear (-20%): mean rep=${m3_bs['bear_zero_cost']['mean_replication_cost']:.2f} (std ${m3_bs['bear_zero_cost']['std_replication_cost']:.2f}, naive payoff ${m3_bs['bear_zero_cost']['mean_naive_discounted_payoff']:.2f})")
    print(f"Bull-Bear Gap: ${m3_bs['bull_bear_gap_dollars']:.2f}")
    print(f"10 bps tx cost: Bull=${m3_bs['break_my_model_tx_10bps']['bull_mean_replication_cost']:.2f}, Bear=${m3_bs['break_my_model_tx_10bps']['bear_mean_replication_cost']:.2f}")


if __name__ == "__main__":
    main()

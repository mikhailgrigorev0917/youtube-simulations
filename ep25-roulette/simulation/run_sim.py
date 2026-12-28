"""Runner for Episode 25: Roulette & The Central Limit Theorem Trap.

Generates deterministic data/results.json and data/research_brief.md.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np

SIM_DIR = Path(__file__).resolve().parent
EP_DIR = SIM_DIR.parent
DATA_DIR = EP_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SIM_DIR))

from model import (  # noqa: E402
    AMERICAN,
    EUROPEAN,
    gamblers_ruin_prob,
    martingale_cycle_win_prob,
    simulate_clt_funnel,
    simulate_double_or_nothing_tournament,
    simulate_early_exit_window,
    simulate_hero_martingale_run,
    simulate_martingale_nights,
    simulate_table_limit_myth,
    simulate_wheel_memory_check,
)


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261225)

    print("1/7 CLT & Law of Large Numbers Funnel (European, 50,000 players, N=1..10,000)...")
    clt_eu = simulate_clt_funnel(rng, EUROPEAN, bet_size=10.0, n_players=50_000, n_sample_paths=40, traj_horizon=1000)

    print("2/7 CLT & Law of Large Numbers Funnel (American, 50,000 players, N=1..10,000)...")
    clt_us = simulate_clt_funnel(rng, AMERICAN, bet_size=10.0, n_players=50_000, n_sample_paths=20, traj_horizon=1000)

    print("3/7 Early-Exit Window analysis (European, N=1..5,000)...")
    early_exit_eu = simulate_early_exit_window(rng, EUROPEAN, bet_size=10.0, start_bankroll=1000.0, n_players=30_000)
    early_exit_us = simulate_early_exit_window(rng, AMERICAN, bet_size=10.0, start_bankroll=1000.0, n_players=30_000)

    print("4/7 Hero Martingale story run (European $1,000, $5 base, $500 cap)...")
    hero_run = simulate_hero_martingale_run(rng, EUROPEAN)

    print("5/7 100-night survival curves (European vs American, 10,000 players each)...")
    nights_eu = simulate_martingale_nights(rng, EUROPEAN, n_players=10_000, n_nights=100, start_bankroll=1000.0, base_bet=5.0, nightly_target=100.0, table_limit=500.0)
    nights_us = simulate_martingale_nights(rng, AMERICAN, n_players=10_000, n_nights=100, start_bankroll=1000.0, base_bet=5.0, nightly_target=100.0, table_limit=500.0)

    print("6/7 10,000,000-spin wheel memory audit + Table-limit myth buster...")
    memory = simulate_wheel_memory_check(rng, EUROPEAN, n_spins=10_000_000, chunk_size=1_000_000)
    table_limit = simulate_table_limit_myth(rng, EUROPEAN, base_bet=5.0, target_profit=100.0, n_players=20_000)

    print("7/7 Double-or-Nothing tournament ($1,000 -> $2,000, 20,000 players x 5 strategies, EU + US)...")
    tourn_eu = simulate_double_or_nothing_tournament(rng, EUROPEAN, n_players=20_000, save_sample_paths=20)
    tourn_us = simulate_double_or_nothing_tournament(rng, AMERICAN, n_players=20_000, save_sample_paths=8)

    total_spins = (
        clt_eu["total_spins"]
        + clt_us["total_spins"]
        + hero_run["total_spins"]
        + nights_eu["total_spins"]
        + nights_us["total_spins"]
        + memory["n_spins"]
        + table_limit["total_spins"]
        + tourn_eu["total_spins"]
        + tourn_us["total_spins"]
    )

    exact_eu_7_cycle = martingale_cycle_win_prob(EUROPEAN, 7)
    exact_us_7_cycle = martingale_cycle_win_prob(AMERICAN, 7)
    exact_flat_ruin_eu = gamblers_ruin_prob(100, 200, EUROPEAN.p_red)
    exact_flat_ruin_us = gamblers_ruin_prob(100, 200, AMERICAN.p_red)
    bold_vs_flat_ratio_eu = EUROPEAN.p_red / exact_flat_ruin_eu
    bold_vs_flat_ratio_us = AMERICAN.p_red / exact_flat_ruin_us

    results = {
        "meta": {
            "episode": "ep25-roulette",
            "seed": 20261225,
            "total_simulated_spins": total_spins,
            "runtime_sec": round(time.perf_counter() - t0, 2),
        },
        "exact_math": {
            "european_pockets": 37,
            "american_pockets": 38,
            "european_p_red_pct": round(100.0 * EUROPEAN.p_red, 2),
            "american_p_red_pct": round(100.0 * AMERICAN.p_red, 2),
            "european_house_edge_pct": round(100.0 * EUROPEAN.house_edge, 2),
            "american_house_edge_pct": round(100.0 * AMERICAN.house_edge, 2),
            "martingale_7_step_win_eu_pct": round(100.0 * exact_eu_7_cycle, 2),
            "martingale_7_step_win_us_pct": round(100.0 * exact_us_7_cycle, 2),
            "martingale_7_loss_sum": 635,
            "martingale_8th_blocked_bet": 640,
            "flat_10_double_up_eu_pct": round(100.0 * exact_flat_ruin_eu, 3),
            "flat_10_double_up_us_pct": round(100.0 * exact_flat_ruin_us, 4),
            "bold_play_double_up_eu_pct": round(100.0 * EUROPEAN.p_red, 2),
            "bold_play_double_up_us_pct": round(100.0 * AMERICAN.p_red, 2),
            "bold_vs_flat_ratio_eu": round(bold_vs_flat_ratio_eu, 1),
            "bold_vs_flat_ratio_us": round(bold_vs_flat_ratio_us, 0),
            "james_bond_coverage_pct": round(100.0 * 25 / 37, 2),
            "american_extra_edge_ratio": round(AMERICAN.house_edge / EUROPEAN.house_edge, 2),
        },
        "clt_european": clt_eu,
        "clt_american": clt_us,
        "early_exit_european": early_exit_eu,
        "early_exit_american": early_exit_us,
        "hero_run": hero_run,
        "nights_european": nights_eu,
        "nights_american": nights_us,
        "memory_check_10m": memory,
        "table_limit_myth": table_limit,
        "tournament_european": tourn_eu,
        "tournament_american": tourn_us,
    }

    out_path = DATA_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Compact Research Brief
    brief_lines = [
        "# Research Brief: Ep25 Roulette & The Central Limit Theorem Trap",
        "",
        f"- **Total simulated spins:** `{total_spins:,}` (seed `20261225`, runtime `{results['meta']['runtime_sec']}s`)",
        f"- **European Wheel (37 pockets, single `0`):** house edge = `{results['exact_math']['european_house_edge_pct']}%`, `P(Red) = {results['exact_math']['european_p_red_pct']}%`",
        f"- **American Wheel (38 pockets, `0 & 00`):** house edge = `{results['exact_math']['american_house_edge_pct']}%` (`{results['exact_math']['american_extra_edge_ratio']}x` worse), `P(Red) = {results['exact_math']['american_p_red_pct']}%`",
        "",
        "## 1. Central Limit Theorem Funnel (European, $10 Flat Red)",
    ]
    for r in clt_eu["checkpoints"]:
        brief_lines.append(
            f"- N=`{r['spins']:>5}`: `P(ahead)` = **`{r['exact_p_profit_pct']}%`** (MC `{r['mc_p_profit_pct']}%`), "
            f"mean `${r['mean_pnl']:,.2f}`, std `${r['std_dev']:,.2f}`, `|drift|/sigma` = `{r['drift_over_sigma']}`"
        )
    brief_lines += ["", "## 2. Central Limit Theorem Funnel (American, $10 Flat Red)"]
    for r in clt_us["checkpoints"]:
        brief_lines.append(
            f"- N=`{r['spins']:>5}`: `P(ahead)` = **`{r['exact_p_profit_pct']}%`**, mean `${r['mean_pnl']:,.2f}`, std `${r['std_dev']:,.2f}`"
        )
    brief_lines += [
        "",
        "## 3. Martingale Hero Run & Table-Limit Myth (European)",
        f"- Single-cycle win (7 doublings max): **`{results['exact_math']['martingale_7_step_win_eu_pct']}%`**",
        f"- Hero run: `{hero_run['cycles_won']}` cycles won, peaked at **`${hero_run['peak_bankroll']}`**, crashed to **`${hero_run['final_bankroll']}`** after `{hero_run['busted_streak']}` straight losses on spin `{hero_run['total_spins']}`.",
        "",
        "## 4. 10,000,000-Spin Wheel Memory Check",
        f"- Max Black streak: **`{memory['max_black_streak']}`** | Max Red streak: **`{memory['max_red_streak']}`** (1913 Monte Carlo: `26`)",
        f"- `P(Red | 12 Blacks)` = `{memory['after_black_streak'][-1]['empirical_p_red_pct']}%` (theory `{memory['after_black_streak'][-1]['theoretical_p_red_pct']}%`)",
        "",
        "## 5. Double-or-Nothing Arena ($1,000 -> $2,000, 20K players/strategy)",
        f"- EU Bold Play **`{results['exact_math']['bold_play_double_up_eu_pct']}%`** vs Flat $10 **`{results['exact_math']['flat_10_double_up_eu_pct']}%`** (**`{results['exact_math']['bold_vs_flat_ratio_eu']}x`**)",
        f"- US Bold Play **`{results['exact_math']['bold_play_double_up_us_pct']}%`** vs Flat $10 **`{results['exact_math']['flat_10_double_up_us_pct']}%`** (**`{results['exact_math']['bold_vs_flat_ratio_us']:.0f}x`**)",
    ]
    for name, s in tourn_eu["strategies"].items():
        brief_lines.append(
            f"- EU `{name}`: double-up **`{s['double_up_pct']}%`**, mean spins `{s['mean_spins']}`, mean wagered **`${s['mean_turnover']:,.2f}`**, mean PnL **`${s['mean_pnl']:,.2f}`**"
        )
    (DATA_DIR / "research_brief.md").write_text("\n".join(brief_lines) + "\n", encoding="utf-8")
    print(f"\nDONE in {results['meta']['runtime_sec']}s! Total spins: {total_spins:,}")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

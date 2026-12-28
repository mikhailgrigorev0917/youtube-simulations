#!/usr/bin/env python3
"""Run exact DP + 1,000,000-game Monte Carlo suite for ep26-werewolf-math."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import simulate_games, solve_no_roles_dp, solve_no_roles_table_sweep  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    t0 = time.time()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Exact DP: classic 12-player table (always vote vs optimal parity skip)
    dp_12_3_always = solve_no_roles_dp(12, 3, optimal_skip=False)
    dp_12_3_skip = solve_no_roles_dp(12, 3, optimal_skip=True)
    dp_12_2_always = solve_no_roles_dp(12, 2, optimal_skip=False)
    dp_12_2_skip = solve_no_roles_dp(12, 2, optimal_skip=True)

    # 2. Exact DP: Odd vs Even parity comparison (N=7..14, w=2)
    parity_sweep = []
    for n in range(7, 15):
        a = solve_no_roles_dp(n, 2, optimal_skip=False)
        s = solve_no_roles_dp(n, 2, optimal_skip=True)
        parity_sweep.append({
            "n_players": n,
            "n_wolves": 2,
            "is_even": n % 2 == 0,
            "skip_day1": s["skip_day1"],
            "village_win_always": round(a["village_win_prob"], 5),
            "village_win_skip": round(s["village_win_prob"], 5),
            "gain_pct_pts": round((s["village_win_prob"] - a["village_win_prob"]) * 100.0, 2),
        })

    # 3. Square-root law sweep (N=6..30)
    table_sweep = solve_no_roles_table_sweep(6, 30)

    # 4. Monte Carlo Arena: Role comparison at N=12 (100k games each -> 800k games!)
    N_ARENA = 100_000
    arena_configs = [
        ("12p_3w_no_roles_always", 12, 3, False, "none", False, 1.0, 101),
        ("12p_3w_no_roles_skip", 12, 3, True, "none", False, 1.0, 102),
        ("12p_3w_dumb_seer", 12, 3, True, "dumb", False, 1.0, 103),
        ("12p_3w_full_seer", 12, 3, True, "full_memory", False, 1.0, 104),
        ("12p_3w_seer_counterclaim", 12, 3, True, "full_memory_counterclaim", False, 1.0, 105),
        ("12p_3w_doctor_only", 12, 3, True, "none", True, 1.0, 106),
        ("12p_3w_seer_cc_doctor", 12, 3, True, "full_memory_counterclaim", True, 1.0, 107),
        ("12p_2w_full_seer_cc", 12, 2, True, "full_memory_counterclaim", False, 1.0, 108),
    ]
    arena_results = {}
    total_mc_games = 0
    for key, n, w, opt_skip, smode, doc, k, seed in arena_configs:
        res = simulate_games(
            N_ARENA, n, w,
            optimal_skip=opt_skip, seer_mode=smode, doctor_enabled=doc,
            lie_detect_k=k, seed=seed,
        )
        arena_results[key] = res
        total_mc_games += N_ARENA
        print(f"  [{key}] vil={res['village_win_prob']*100:.2f}% wolf={res['wolf_win_prob']*100:.2f}% avg_days={res['avg_days']:.2f}")

    # 5. Lie-Detection Skill S-curve sweep (k = 1.0 .. 5.0 -> 200k more games = 1,000,000 total!)
    k_values = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0]
    N_SWEEP = 10_000
    skill_curves = {"no_roles_3w": [], "seer_cc_3w": [], "seer_cc_doc_3w": [], "no_roles_2w": []}
    for i, k in enumerate(k_values):
        r1 = simulate_games(N_SWEEP, 12, 3, optimal_skip=True, seer_mode="none", doctor_enabled=False, lie_detect_k=k, seed=200 + i)
        r2 = simulate_games(N_SWEEP, 12, 3, optimal_skip=True, seer_mode="full_memory_counterclaim", doctor_enabled=False, lie_detect_k=k, seed=300 + i)
        r3 = simulate_games(N_SWEEP, 12, 3, optimal_skip=True, seer_mode="full_memory_counterclaim", doctor_enabled=True, lie_detect_k=k, seed=400 + i)
        r4 = simulate_games(N_SWEEP, 12, 2, optimal_skip=True, seer_mode="none", doctor_enabled=False, lie_detect_k=k, seed=500 + i)
        skill_curves["no_roles_3w"].append({"k": k, "village_win": r1["village_win_prob"], "wolf_win": r1["wolf_win_prob"]})
        skill_curves["seer_cc_3w"].append({"k": k, "village_win": r2["village_win_prob"], "wolf_win": r2["wolf_win_prob"]})
        skill_curves["seer_cc_doc_3w"].append({"k": k, "village_win": r3["village_win_prob"], "wolf_win": r3["wolf_win_prob"]})
        skill_curves["no_roles_2w"].append({"k": k, "village_win": r4["village_win_prob"], "wolf_win": r4["wolf_win_prob"]})
        total_mc_games += 4 * N_SWEEP

    # 6. Bonus exact DP: optimal wolf count at common party sizes
    party_sizes = [6, 8, 10, 12, 16, 20, 24]
    party_table = []
    for n in party_sizes:
        row = next(r for r in table_sweep if r["n_players"] == n)
        best_setup = min(row["setups"], key=lambda s: abs(s["village_win_optimal_skip"] - 0.5))
        party_table.append({
            "n_players": n,
            "fair_w": best_setup["w"],
            "village_win_at_fair_w": best_setup["village_win_optimal_skip"],
            "wolf_win_at_fair_w": best_setup["wolf_win_optimal_skip"],
            "sqrt_n": row["sqrt_n_approx"],
        })

    results = {
        "episode": "ep26-werewolf-math",
        "total_mc_games": total_mc_games,
        "runtime_sec": round(time.time() - t0, 2),
        "seed": 20261226,
        "dp_headlines": {
            "12p_3w_always_vote": dp_12_3_always,
            "12p_3w_optimal_skip": dp_12_3_skip,
            "12p_2w_always_vote": dp_12_2_always,
            "12p_2w_optimal_skip": dp_12_2_skip,
        },
        "parity_sweep": parity_sweep,
        "party_table": party_table,
        "table_sweep_6_30": table_sweep,
        "arena_12p": arena_results,
        "skill_curves_12p": skill_curves,
    }
    out_path = DATA_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDONE! Total MC games: {total_mc_games:,} in {results['runtime_sec']}s -> {out_path}")
    print(f"Exact DP 12p 3w (always vote): wolves win {dp_12_3_always['wolf_win_prob']*100:.2f}%")
    print(f"Exact DP 12p 3w (opt skip):    wolves win {dp_12_3_skip['wolf_win_prob']*100:.2f}% (skip Day 1={dp_12_3_skip['skip_day1']})")
    print(f"Exact DP 12p 2w (always vote): wolves win {dp_12_2_always['wolf_win_prob']*100:.2f}%")
    print(f"Exact DP 12p 2w (opt skip):    wolves win {dp_12_2_skip['wolf_win_prob']*100:.2f}% (skip Day 1={dp_12_2_skip['skip_day1']})")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
episodes/ep22-paradoxes-of-choice/simulation/run_all.py

Runs all 10 Paradoxes of Choice simulations (100,000 trials each) and writes
episodes/ep22-paradoxes-of-choice/data/results.json (Single Source of Truth).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from paradoxes import DEFAULT_TRIALS, run_all_simulations

EP_DIR = Path(__file__).resolve().parent.parent
OUT_PATH = EP_DIR / "data" / "results.json"


def main() -> None:
    t0 = time.perf_counter()
    results = run_all_simulations(n_trials=DEFAULT_TRIALS)
    elapsed = round(time.perf_counter() - t0, 2)
    results["runtime_seconds"] = elapsed

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    p = results["paradoxes"]
    print(f"[DONE] Generated {OUT_PATH} in {elapsed}s")
    print(f"  1. Jam Paradox:      Overload 6={p['01_jam_paradox']['overload_at_6_pct']}% -> 24={p['01_jam_paradox']['overload_at_24_pct']}% | Clear 6={p['01_jam_paradox']['clear_at_6_pct']}% -> 50={p['01_jam_paradox']['clear_at_50_pct']}%")
    print(f"  2. Truel:            Ground={p['02_truel']['shoot_ground']} | Banned={p['02_truel']['shoot_sniper_miss_banned']}")
    print(f"  3. Five Pirates:     @10% noise Greedy={p['03_five_pirates']['at_10pct_noise']['greedy_98_survival_pct']}% (EV {p['03_five_pirates']['at_10pct_noise']['greedy_98_ev_gold']}) vs Insure96={p['03_five_pirates']['at_10pct_noise']['insurance_96_survival_pct']}% (EV {p['03_five_pirates']['at_10pct_noise']['insurance_96_ev_gold']})")
    print(f"  4. Traveler Dilemma: R=2 Gen50={p['04_travelers_dilemma']['r2_summary']['gen_50_mean']} Gen500={p['04_travelers_dilemma']['r2_summary']['gen_500_mean']} | R=25 Gen50={p['04_travelers_dilemma']['r25_summary']['gen_50_mean']} Gen500={p['04_travelers_dilemma']['r25_summary']['gen_500_mean']}")
    print(f"  5. Winner's Curse:   N=2 profit={p['05_winners_curse']['at_2_bidders']['avg_naive_profit']} | N=50 profit={p['05_winners_curse']['at_50_bidders']['avg_naive_profit']} (bid {p['05_winners_curse']['at_50_bidders']['avg_winning_bid']})")
    print(f"  6. Centipede:        0% coop={p['06_centipede']['textbook_alpha_0']} | 5% coop={p['06_centipede']['at_5pct_cooperators']}")
    print(f"  7. Condorcet:        3 cand={p['07_condorcet']['cycle_3_candidates_pct']}% | 5 cand={p['07_condorcet']['cycle_5_candidates_pct']}% | 7 cand={p['07_condorcet']['cycle_7_candidates_pct']}%")
    print(f"  8. Allais:           @50K={p['08_allais']['at_50k']['prospect_crra_choice']} (pure CRRA={p['08_allais']['at_50k']['pure_crra_choice']}) | @1M={p['08_allais']['at_1m']['prospect_crra_choice']} | flip_to_BD={p['08_allais']['wealth_flip_to_BD']}")
    print(f"  9. Ellsberg:         Known={p['09_ellsberg']['known_urn_ev']} | Nature={p['09_ellsberg']['nature_unknown_urn_ev']} | Adv60%={p['09_ellsberg']['adversarial_60pct']['unknown_urn_ev']} | Adv100%={p['09_ellsberg']['adversarial_100pct']['unknown_urn_ev']}")
    print(f" 10. Newcomb:          @51%={p['10_newcomb']['at_51pct']} | @99%={p['10_newcomb']['at_99pct']}")


if __name__ == "__main__":
    main()

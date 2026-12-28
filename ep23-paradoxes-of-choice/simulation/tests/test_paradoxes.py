"""
episodes/ep22-paradoxes-of-choice/simulation/tests/test_paradoxes.py

Mathematical invariant & sanity tests for all 10 Paradoxes of Choice simulations.
"""

from __future__ import annotations

import sys
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parent.parent
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from paradoxes import (
    simulate_allais,
    simulate_centipede,
    simulate_condorcet,
    simulate_ellsberg,
    simulate_five_pirates,
    simulate_jam_paradox,
    simulate_newcomb,
    simulate_travelers_dilemma,
    simulate_truel,
    simulate_winners_curse,
)


def test_jam_paradox_phase_transition() -> None:
    res = simulate_jam_paradox(n_trials=20_000)
    # In high-friction overload regime, 6 options strongly outperforms 24 options
    assert res["overload_at_6_pct"] > res["overload_at_24_pct"] * 2.0
    # In clear-preference regime, more options strictly increases conversion
    assert res["clear_at_50_pct"] > res["clear_at_24_pct"] > res["clear_at_6_pct"]


def test_truel_weak_beats_sniper() -> None:
    res = simulate_truel(n_trials=30_000)
    g = res["shoot_ground"]
    # Exact analytical values for (1/3, 2/3, 1): Weak=40.74%, Medium=37.04%, Sniper=22.22%
    assert 39.0 <= g["weak_pct"] <= 42.5
    assert 20.5 <= g["sniper_pct"] <= 24.0
    assert g["weak_pct"] > g["medium_pct"] > g["sniper_pct"]
    # Shooting the ground strictly beats shooting Sniper (banning intentional miss)
    assert res["ground_vs_banned_gain_pp"] > 8.0


def test_five_pirates_trembling_hand() -> None:
    res = simulate_five_pirates(n_trials=30_000)
    # At 10% spite noise, analytical survival: greedy=81.0%, insurance=97.2%
    at10 = res["at_10pct_noise"]
    assert 79.5 <= at10["greedy_98_survival_pct"] <= 82.5
    assert 96.0 <= at10["insurance_96_survival_pct"] <= 98.5
    assert at10["insurance_96_ev_gold"] > at10["greedy_98_ev_gold"] + 10.0


def test_travelers_dilemma_bonus_bifurcation() -> None:
    res = simulate_travelers_dilemma()
    # At Gen 50, R=2 stays high while R=25 collapses sharply downward
    assert res["r2_summary"]["gen_50_mean"] > 80.0
    assert res["r25_summary"]["gen_50_mean"] < 35.0
    assert res["r2_summary"]["gen_500_mean"] > res["r25_summary"]["gen_500_mean"] + 50.0


def test_winners_curse_scales_with_bidders() -> None:
    res = simulate_winners_curse(n_trials=30_000)
    assert res["at_2_bidders"]["avg_naive_profit"] < 0.0
    assert res["at_50_bidders"]["avg_naive_profit"] < res["at_10_bidders"]["avg_naive_profit"] < res["at_2_bidders"]["avg_naive_profit"]
    # E[max of 50 N(0,1)] ~ 2.25 -> 2.25 * 20 = $45 loss
    assert -48.0 <= res["at_50_bidders"]["avg_naive_profit"] <= -42.0


def test_centipede_cooperators_break_backward_induction() -> None:
    res = simulate_centipede(n_trials=30_000)
    assert res["textbook_alpha_0"]["optimal_stop_move"] == 1
    assert res["textbook_alpha_0"]["expected_payout"] == 4.0
    # At 5% cooperators, optimal stop jumps far past move 1 and payout multiplies
    assert res["at_5pct_cooperators"]["optimal_stop_move"] >= 7
    assert res["at_5pct_cooperators"]["expected_payout"] > 40.0


def test_condorcet_cycle_increases_with_candidates() -> None:
    res = simulate_condorcet(n_trials=10_000)
    # Impartial Culture 3 candidates (~8.7% for large n) < 5 candidates (~25%) < 7 candidates (~37%)
    assert 7.0 <= res["cycle_3_candidates_pct"] <= 10.5
    assert res["cycle_7_candidates_pct"] > res["cycle_5_candidates_pct"] > res["cycle_3_candidates_pct"]


def test_allais_wealth_flip() -> None:
    res = simulate_allais(n_trials=30_000)
    # At $50K net worth, CRRA + Prospect certainty weighting picks AD (classic Allais paradox);
    # once net worth reaches $500K+, it flips to BD.
    assert res["at_50k"]["prospect_crra_choice"] == "AD"
    assert res["at_1m"]["prospect_crra_choice"] == "BD"
    assert res["at_100m"]["prospect_crra_choice"] == "BD"
    assert res["wealth_flip_to_BD"] == 500_000


def test_ellsberg_nature_vs_adversary() -> None:
    res = simulate_ellsberg(n_trials=30_000)
    assert abs(res["known_urn_ev"] - 50.0) < 1.5
    assert abs(res["nature_unknown_urn_ev"] - 50.0) < 1.5
    assert res["adversarial_60pct"]["unknown_urn_ev"] < 25.0
    assert res["adversarial_100pct"]["unknown_urn_ev"] == 0.0


def test_newcomb_crossover_at_50_05() -> None:
    res = simulate_newcomb(n_trials=30_000)
    assert res["exact_crossover_pct"] == 50.05
    # At 51% accuracy, One-Boxer already beats Two-Boxer (~$510K vs ~$491K)
    assert res["at_51pct"]["one_box_advantage"] > 10_000
    # At 99% accuracy, One-Boxer averages ~$990K vs ~$11K
    assert res["at_99pct"]["one_box_ev"] > 975_000
    assert res["at_99pct"]["two_box_ev"] < 20_000

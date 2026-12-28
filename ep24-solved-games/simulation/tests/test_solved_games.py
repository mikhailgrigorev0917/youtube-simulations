"""
Pytest verification suite for Episode 24: Solved Games (`data/results.json`).
Validates exact mathematical theorems, boundary conditions, and simulation consistency.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

RESULTS_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "results.json"


@pytest.fixture(scope="module")
def data():
    assert RESULTS_PATH.exists(), f"Missing {RESULTS_PATH}. Run run_all.py first."
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def test_tic_tac_toe_exact_enumeration(data):
    ttt = data["01_tic_tac_toe"]
    assert ttt["perfect_verdict"] == "draw"
    assert ttt["reachable_states"] == 5478
    assert ttt["terminal_games"]["total_games"] == 255168
    assert ttt["terminal_games"]["x_wins"] == 131184
    assert ttt["terminal_games"]["o_wins"] == 77904
    assert ttt["terminal_games"]["draws"] == 46080
    # Zero noise must be 100% draw
    assert ttt["noise_curve"][0]["draw_pct"] == 100.0
    assert len(ttt["noise_curve"]) >= 120
    # MC cross-check within 1.0 percentage point of exact DP
    dp_x = ttt["at_10pct_noise"]["x_win_pct"]
    mc_x = ttt["mc_100k_at_10pct_noise"]["x_win_pct"]
    assert abs(dp_x - mc_x) < 1.0


def test_nim_bouton_theorem(data):
    nim = data["02_nim"]
    assert nim["classic_board"] == [3, 5, 7]
    assert nim["classic_initial_xor"] == 1
    assert nim["classic_winning_first_moves"] == 3  # take 1 from any of 3, 5, or 7
    assert nim["random_3heap_1_to_15"]["total_boards"] == 3375
    assert nim["random_3heap_1_to_15"]["p1_winning_pct"] > 90.0
    assert nim["classic_mistake_cliff"]["curve"][0]["p1_win_pct"] == 100.0
    assert len(nim["classic_mistake_cliff"]["curve"]) >= 120


def test_chomp_strategy_stealing_and_uniqueness(data):
    chomp = data["03_chomp"]
    for size, sol in chomp["boards"].items():
        assert sol["p1_wins_perfect"] is True, f"P1 must win {size} Chomp"
        assert sol["num_winning_first_moves"] >= 1
    # Square boards n x n always have unique winning move (1, 1)
    assert chomp["boards"]["4x4"]["winning_first_moves"] == [[1, 1]]
    assert chomp["boards"]["5x5"]["winning_first_moves"] == [[1, 1]]
    # 4x5 has a unique winning move (high trap rate > 90%)
    assert chomp["boards"]["4x5"]["num_winning_first_moves"] == 1
    assert chomp["boards"]["4x5"]["trap_rate_pct"] > 94.0


def test_connect_four_center_dominance(data):
    c4 = data["04_connect_four"]
    assert c4["allis_1988"]["total_reachable_positions"] == 4531985219092
    assert c4["allis_1988"]["opening_column_verdicts"]["4"] == "p1_win"
    assert c4["center_col4_win_pct"] > c4["edge_col1_win_pct"] + 5.0


def test_hex_brouwer_no_draws(data):
    hx = data["05_hex"]
    bv = hx["brouwer_11x11_verification"]
    assert bv["draws"] == 0
    assert bv["both_wins"] == 0
    assert bv["p1_wins"] + bv["p2_wins"] == bv["boards_tested"]
    assert hx["exact_3x3"]["p1_wins_perfect"] is True
    assert hx["heatmap_7x7"]["center_win_pct"] > 55.0


def test_othello_exact_4x4_and_8x8_reversal(data):
    oth = data["06_othello"]
    assert oth["exact_4x4"]["winner"] == "p2"
    assert oth["exact_4x4"]["p2_stones"] > oth["exact_4x4"]["p1_stones"]
    b8 = oth["battle_8x8_greedy_vs_mobility"]
    assert b8["mobility_win_pct"] > 70.0
    assert b8["greedy_peak_lead_disks"] > 2.0
    assert b8["final_greedy_minus_mobility_disks"] < -5.0
    assert len(b8["disk_diff_curve"]) >= 120


def test_zermelo_complexity_and_mcts(data):
    zm = data["07_zermelo_complexity"]
    assert zm["zermelo_theorem_year"] == 1913
    assert len(zm["complexity_ladder"]) == 8
    mcts = zm["mcts_chomp_4x5_convergence"]
    assert len(mcts["curve"]) >= 120
    # Empirical trap discovery: random-rollout MCTS gets fooled (< 15%), while exact Minimax locks in
    assert mcts["tree_uct_at_4000_pct"] < 15.0
    assert mcts["minimax_first_solving_depth"] is not None
    assert mcts["minimax_first_solving_depth"] <= 12

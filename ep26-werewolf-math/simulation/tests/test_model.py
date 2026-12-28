"""Unit tests verifying exact DP math, parity law, and Monte Carlo consistency for ep26."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model import simulate_games, solve_no_roles_dp  # noqa: E402


def test_boundary_conditions():
    assert solve_no_roles_dp(5, 0)["village_win_prob"] == 1.0
    assert solve_no_roles_dp(4, 2)["village_win_prob"] == 0.0
    assert solve_no_roles_dp(6, 3)["wolf_win_prob"] == 1.0


def test_12p_3w_wolves_heavily_favored():
    always = solve_no_roles_dp(12, 3, optimal_skip=False)
    skip = solve_no_roles_dp(12, 3, optimal_skip=True)
    # Wolves dominate a 12-player 3-wolf vanilla table
    assert always["wolf_win_prob"] > 0.70
    assert skip["wolf_win_prob"] > 0.65
    # Optimal skip policy is strictly >= always vote for the village
    assert skip["village_win_prob"] >= always["village_win_prob"]


def test_even_table_skip_parity():
    # On even tables with no roles, skipping Day 1 should strictly help or equal voting
    for n in (8, 10, 12):
        always = solve_no_roles_dp(n, 2, optimal_skip=False)
        skip = solve_no_roles_dp(n, 2, optimal_skip=True)
        assert skip["skip_day1"] is True
        assert skip["village_win_prob"] > always["village_win_prob"]


def test_dp_vs_monte_carlo_agreement():
    dp = solve_no_roles_dp(12, 3, optimal_skip=False)
    mc = simulate_games(30_000, 12, 3, optimal_skip=False, seer_mode="none", doctor_enabled=False, seed=42)
    assert abs(dp["village_win_prob"] - mc["village_win_prob"]) < 0.015


def test_full_memory_seer_beats_dumb_seer():
    dumb = simulate_games(15_000, 12, 3, optimal_skip=True, seer_mode="dumb", seed=7)
    full = simulate_games(15_000, 12, 3, optimal_skip=True, seer_mode="full_memory", seed=7)
    assert full["village_win_prob"] > dumb["village_win_prob"]


def test_doctor_helps_village():
    no_doc = simulate_games(20_000, 12, 3, optimal_skip=False, seer_mode="none", doctor_enabled=False, seed=9)
    with_doc = simulate_games(20_000, 12, 3, optimal_skip=False, seer_mode="none", doctor_enabled=True, seed=9)
    assert with_doc["village_win_prob"] > no_doc["village_win_prob"]
    # With a revealed Seer, a smart Doctor protecting the Seer helps dramatically
    seer_no_doc = simulate_games(20_000, 12, 3, optimal_skip=True, seer_mode="full_memory", doctor_enabled=False, seed=9)
    seer_with_doc = simulate_games(20_000, 12, 3, optimal_skip=True, seer_mode="full_memory", doctor_enabled=True, seed=9)
    assert seer_with_doc["village_win_prob"] > seer_no_doc["village_win_prob"] + 0.05


def test_counterclaim_hurts_village_vs_full_memory():
    full = simulate_games(20_000, 12, 3, optimal_skip=True, seer_mode="full_memory", seed=13)
    cc = simulate_games(20_000, 12, 3, optimal_skip=True, seer_mode="full_memory_counterclaim", seed=13)
    assert cc["village_win_prob"] < full["village_win_prob"]


def test_lie_detection_monotonic():
    low = simulate_games(10_000, 12, 3, optimal_skip=True, seer_mode="none", lie_detect_k=1.0, seed=11)
    high = simulate_games(10_000, 12, 3, optimal_skip=True, seer_mode="none", lie_detect_k=3.0, seed=11)
    assert high["village_win_prob"] > low["village_win_prob"] + 0.15

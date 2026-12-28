"""Unit tests for Episode 25: Roulette & The Central Limit Theorem Trap."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import pytest

SIM_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = SIM_DIR.parent / "data"
sys.path.insert(0, str(SIM_DIR))

from model import (  # noqa: E402
    AMERICAN,
    EUROPEAN,
    _exact_profit_prob_binomial,
    gamblers_ruin_prob,
    martingale_cycle_win_prob,
)


def test_wheel_edges():
    assert abs(EUROPEAN.house_edge - 1 / 37) < 1e-12
    assert abs(AMERICAN.house_edge - 2 / 38) < 1e-12
    assert abs(EUROPEAN.p_red - 18 / 37) < 1e-12
    assert abs(AMERICAN.p_red - 18 / 38) < 1e-12
    assert 1.9 < AMERICAN.house_edge / EUROPEAN.house_edge < 2.0


def test_clt_profit_probability_collapses_monotonically():
    p1 = _exact_profit_prob_binomial(1, EUROPEAN.p_red)
    p25 = _exact_profit_prob_binomial(25, EUROPEAN.p_red)
    p100 = _exact_profit_prob_binomial(100, EUROPEAN.p_red)
    p1000 = _exact_profit_prob_binomial(1000, EUROPEAN.p_red)
    p10000 = _exact_profit_prob_binomial(10000, EUROPEAN.p_red)
    assert abs(p1 - 18 / 37) < 1e-9
    # Using odd/large checkpoints avoids the N=10 even-tie dip (P(5 wins, 5 losses) ~24.5%)
    assert p1 > p25 > p100 > p1000 > p10000
    assert 0.40 < p25 < 0.48
    assert 0.17 < p1000 < 0.22
    assert p10000 < 0.005


def test_bold_play_dominates_flat_grinder():
    flat_eu = gamblers_ruin_prob(100, 200, EUROPEAN.p_red)
    bold_eu = EUROPEAN.p_red
    assert bold_eu / flat_eu > 100.0
    assert 0.004 < flat_eu < 0.005

    flat_us = gamblers_ruin_prob(100, 200, AMERICAN.p_red)
    bold_us = AMERICAN.p_red
    assert bold_us / flat_us > 15000.0


def test_martingale_7_step_win_rate():
    p7_eu = martingale_cycle_win_prob(EUROPEAN, 7)
    p7_us = martingale_cycle_win_prob(AMERICAN, 7)
    assert 0.990 < p7_eu < 0.992
    assert 0.988 < p7_us < 0.990


def test_results_json_integrity():
    results_path = DATA_DIR / "results.json"
    if not results_path.exists():
        pytest.skip("results.json not generated yet")
    data = json.loads(results_path.read_text(encoding="utf-8"))
    assert data["meta"]["episode"] == "ep25-roulette"
    assert data["meta"]["total_simulated_spins"] > 50_000_000
    eu_clt = data["clt_european"]["checkpoints"]
    assert eu_clt[0]["exact_p_profit_pct"] > 48.0
    assert eu_clt[-1]["exact_p_profit_pct"] < 1.0
    assert data["hero_run"]["busted_streak"] >= 7
    assert data["tournament_european"]["strategies"]["bold_play"]["double_up_pct"] > 47.0
    assert data["tournament_european"]["strategies"]["flat_grinder"]["double_up_pct"] < 1.5

"""Pytest verification suite for ep30-mit-quant-finance simulations."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest  # noqa: E402

SIM_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SIM_DIR))

from simulator import bs_call_price, run_all_simulations  # noqa: E402


@pytest.fixture(scope="module")
def sim_results():
    return run_all_simulations(seed=42)


def test_deterministic_reproducibility(sim_results):
    r2 = run_all_simulations(seed=42)
    assert sim_results["module1_var_collapse"]["metrics"] == r2["module1_var_collapse"]["metrics"]
    assert sim_results["module2_markowitz_crisis"]["portfolios"] == r2["module2_markowitz_crisis"]["portfolios"]
    assert sim_results["module3_ito_and_bs"]["black_scholes_delta_hedge"]["bull_zero_cost"] == (
        r2["module3_ito_and_bs"]["black_scholes_delta_hedge"]["bull_zero_cost"]
    )


def test_curve_densities_at_least_150_points(sim_results):
    r = sim_results
    assert len(r["module1_var_collapse"]["curves"]["years"]) >= 150
    assert len(r["module1_var_collapse"]["curves"]["hero_crash_path_dollars"]) >= 150
    assert len(r["module2_markowitz_crisis"]["curves"]["frontier_vol_pct"]) >= 150
    assert len(r["module2_markowitz_crisis"]["curves"]["days"]) >= 150
    assert len(r["module3_ito_and_bs"]["ito_volatility_tax"]["curves"]["years"]) >= 150
    assert len(r["module3_ito_and_bs"]["black_scholes_delta_hedge"]["curves"]["days"]) >= 150


def test_module1_fat_tails_break_var_and_leverage(sim_results):
    m1 = sim_results["module1_var_collapse"]["metrics"]
    assert m1["fat_tail"]["avg_var_breaches_10y"] > m1["gaussian"]["avg_var_breaches_10y"] * 1.5
    assert m1["fat_tail"]["cvar_99_1d_pct"] > m1["gaussian"]["cvar_99_1d_pct"] * 1.3
    assert m1["fat_tail"]["ruin_rate_3x_pct"] > m1["gaussian"]["ruin_rate_3x_pct"] + 15.0


def test_module2_markowitz_and_crisis_correlation_collapse(sim_results):
    m2 = sim_results["module2_markowitz_crisis"]
    ms = m2["portfolios"]["max_sharpe"]
    rp = m2["portfolios"]["risk_parity"]
    ew = m2["portfolios"]["equal_weight"]

    # Max Sharpe dominates Equal Weight and random scatter median in normal regime
    assert ms["normal"]["sharpe"] > ew["normal"]["sharpe"]
    scatter_sharpe = m2["curves"]["scatter_sharpe"]
    median_rand_sharpe = sorted(scatter_sharpe)[len(scatter_sharpe) // 2]
    assert ms["normal"]["sharpe"] > median_rand_sharpe

    # Crisis correlation spike more than doubles Max Sharpe volatility and flips Sharpe deeply negative
    assert m2["parameters"]["avg_risk_asset_corr_crisis"] > m2["parameters"]["avg_risk_asset_corr_normal"] + 0.4
    assert ms["crisis"]["vol_pct"] > ms["normal"]["vol_pct"] * 2.0
    assert ms["crisis"]["sharpe"] < -0.5

    # Risk Parity and Max Sharpe (with Treasury hedge) both cushion crisis drawdown vs Equal Weight
    assert rp["mc_stress"]["median_crisis_max_dd_pct"] < ew["mc_stress"]["median_crisis_max_dd_pct"]
    assert ms["mc_stress"]["median_crisis_max_dd_pct"] < ew["mc_stress"]["median_crisis_max_dd_pct"]


def test_module3_ito_drag_matches_theory(sim_results):
    summary = sim_results["module3_ito_and_bs"]["ito_volatility_tax"]["summary"]
    for key, sig in (("sigma_10", 0.10), ("sigma_25", 0.25), ("sigma_50", 0.50)):
        expected = math.exp(-0.5 * sig * sig * 10.0)
        assert abs(summary[key]["empirical_median_10y"] - expected) < 0.04


def test_l19_two_horse_race_exact_mit_slide(sim_results):
    hr = sim_results["l19_two_horse_race"]
    assert hr["true_prob_odds_4_to_1"]["pnl_if_horse1_wins"] == 10_000.0
    assert hr["true_prob_odds_4_to_1"]["pnl_if_horse2_wins"] == -2_500.0
    assert hr["true_prob_odds_4_to_1"]["expected_pnl"] == 0.0
    assert hr["risk_neutral_odds_5_to_1"]["pnl_if_horse1_wins"] == 0.0
    assert hr["risk_neutral_odds_5_to_1"]["pnl_if_horse2_wins"] == 0.0


def test_module3_black_scholes_delta_hedge_paradox(sim_results):
    bs = sim_results["module3_ito_and_bs"]["black_scholes_delta_hedge"]
    c_bs = bs["theoretical_bs_price"]
    assert abs(c_bs - bs_call_price(100, 100, 1.0, 0.04, 0.25)) < 0.01

    bull_mean = bs["bull_zero_cost"]["mean_replication_cost"]
    bear_mean = bs["bear_zero_cost"]["mean_replication_cost"]

    # Naive discounted payoffs are wildly different (+40% vs -20% drift)
    assert bs["bull_zero_cost"]["mean_naive_discounted_payoff"] - bs["bear_zero_cost"]["mean_naive_discounted_payoff"] > 30.0

    # Yet dynamic delta-hedging replication converges to C_BS regardless of drift
    assert abs(bull_mean - c_bs) < 0.35
    assert abs(bear_mean - c_bs) < 0.35
    assert abs(bull_mean - bear_mean) < 0.35

    # Break-My-Model: 10 bps transaction cost strictly increases replication cost
    tx = bs["break_my_model_tx_10bps"]
    assert tx["bull_mean_replication_cost"] > bull_mean + 0.15
    assert tx["bear_mean_replication_cost"] > bear_mean + 0.15

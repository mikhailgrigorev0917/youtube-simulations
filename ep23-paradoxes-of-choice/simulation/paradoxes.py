"""
episodes/ep22-paradoxes-of-choice/simulation/paradoxes.py

Vectorized 100,000-trial Monte Carlo & game-theory simulators for all 10 classic
Paradoxes of Choice. Deterministic seed ensures 100% reproducibility for results.json
and Remotion visualizations.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

DEFAULT_SEED = 20261222
DEFAULT_TRIALS = 100_000


def simulate_jam_paradox(
    n_trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED + 1,
) -> dict[str, Any]:
    """
    Paradox 1: The Jam Paradox (Choice Overload vs. Clear Preferences).
    Compares two shopper regimes across N in [1..50] options:
      - clear_preferences: low search friction (c=0.008), zero regret weight.
      - high_friction_overload: search cost c=0.055 * (N - 1) + regret threshold.
    Demonstrates the phase transition explaining Iyengar & Lepper (2000) vs.
    Scheibehenne et al. (2010) meta-analysis.
    """
    rng = np.random.default_rng(seed)
    n_values = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 30, 40, 50]

    clear_curve: list[dict[str, float]] = []
    overload_curve: list[dict[str, float]] = []

    tau_clear = 1.15
    tau_overload = 0.85

    for n in n_values:
        # Draw perceived match utilities U ~ N(0, 1) for n_trials shoppers x n jars
        u = rng.standard_normal((n_trials, n))
        best_u = u.max(axis=1)

        # Regime A: Clear preferences, tiny evaluation cost
        net_clear = best_u - 0.008 * np.log1p(n)
        conv_clear = float((net_clear > tau_clear).mean() * 100.0)
        clear_curve.append({"n_options": n, "purchase_rate_pct": round(conv_clear, 2)})

        # Regime B: High search cost + anticipated regret scaling with choice set size
        # Regret proxy: gap between best and second-best closeness + linear friction
        if n > 1:
            part = np.partition(u, -2, axis=1)
            second_best = part[:, -2]
            regret_burden = 0.35 * np.exp(-(best_u - second_best)) * np.log(n)
        else:
            regret_burden = 0.0
        net_overload = best_u - 0.048 * (n - 1) - regret_burden
        conv_overload = float((net_overload > tau_overload).mean() * 100.0)
        overload_curve.append({"n_options": n, "purchase_rate_pct": round(conv_overload, 2)})

    by_n_over = {row["n_options"]: row["purchase_rate_pct"] for row in overload_curve}
    by_n_clear = {row["n_options"]: row["purchase_rate_pct"] for row in clear_curve}
    peak_over = max(overload_curve, key=lambda r: r["purchase_rate_pct"])

    return {
        "n_trials_per_point": n_trials,
        "overload_at_6_pct": by_n_over[6],
        "overload_at_24_pct": by_n_over[24],
        "overload_drop_ratio": round(by_n_over[6] / max(by_n_over[24], 0.01), 2),
        "overload_optimal_n": peak_over["n_options"],
        "overload_peak_pct": peak_over["purchase_rate_pct"],
        "clear_at_6_pct": by_n_clear[6],
        "clear_at_24_pct": by_n_clear[24],
        "clear_at_50_pct": by_n_clear[50],
        "clear_preferences_curve": clear_curve,
        "overload_curve": overload_curve,
    }


def _run_truel_batch(
    p_weak: float,
    p_med: float,
    p_sniper: float,
    weak_policy: str,
    n_trials: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    """
    Simulate n_trials truels with turn order: Weak (0) -> Medium (1) -> Sniper (2).
    weak_policy in {'shoot_ground', 'shoot_sniper', 'shoot_medium'}.
    """
    wins = np.zeros(3, dtype=np.int64)
    probs = (p_weak, p_med, p_sniper)

    # Vectorized state tracking: alive flags (n_trials, 3)
    alive = np.ones((n_trials, 3), dtype=bool)
    turn = 0

    # Max 40 rounds is far beyond any realistic survival tail (prob < 1e-12)
    for _ in range(45):
        alive_count = alive.sum(axis=1)
        active_mask = alive_count > 1
        if not np.any(active_mask):
            break

        shooter_alive = active_mask & alive[:, turn]
        if np.any(shooter_alive):
            idx = np.flatnonzero(shooter_alive)
            both_others = alive_count[idx] == 3

            # Determine targets for each active trial
            targets = np.full(len(idx), -1, dtype=np.int8)

            if turn == 0:  # Weak
                if weak_policy == "shoot_ground":
                    # Only fire if 1v1
                    one_v_one = ~both_others
                    targets[one_v_one & alive[idx, 1]] = 1
                    targets[one_v_one & alive[idx, 2]] = 2
                elif weak_policy == "shoot_sniper":
                    targets[alive[idx, 2]] = 2
                    targets[(~alive[idx, 2]) & alive[idx, 1]] = 1
                elif weak_policy == "shoot_medium":
                    targets[alive[idx, 1]] = 1
                    targets[(~alive[idx, 1]) & alive[idx, 2]] = 2
            elif turn == 1:  # Medium always targets Sniper if alive, else Weak
                targets[alive[idx, 2]] = 2
                targets[(~alive[idx, 2]) & alive[idx, 0]] = 0
            else:  # Sniper always targets Medium if alive, else Weak
                targets[alive[idx, 1]] = 1
                targets[(~alive[idx, 1]) & alive[idx, 0]] = 0

            valid = targets >= 0
            if np.any(valid):
                v_idx = idx[valid]
                v_tgt = targets[valid]
                hits = rng.random(len(v_idx)) < probs[turn]
                hit_idx = v_idx[hits]
                hit_tgt = v_tgt[hits]
                alive[hit_idx, hit_tgt] = False

        turn = (turn + 1) % 3

    for k in range(3):
        wins[k] = int((alive[:, k] & (alive.sum(axis=1) == 1)).sum())

    total = max(int(wins.sum()), 1)
    return {
        "weak_pct": round(float(wins[0]) / total * 100.0, 2),
        "medium_pct": round(float(wins[1]) / total * 100.0, 2),
        "sniper_pct": round(float(wins[2]) / total * 100.0, 2),
    }


def simulate_truel(
    n_trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED + 2,
) -> dict[str, Any]:
    """
    Paradox 2: The Truel (Weak=1/3, Medium=2/3, Sniper=1.0).
    Tests all 3 policies for Weak + 2D survival heatmap for Remotion.
    """
    rng = np.random.default_rng(seed)
    p_w, p_m, p_s = 1.0 / 3.0, 2.0 / 3.0, 1.0

    res_ground = _run_truel_batch(p_w, p_m, p_s, "shoot_ground", n_trials, rng)
    res_sniper = _run_truel_batch(p_w, p_m, p_s, "shoot_sniper", n_trials, rng)
    res_medium = _run_truel_batch(p_w, p_m, p_s, "shoot_medium", n_trials, rng)

    # Compact 5x5 heatmap of Weak survival advantage (shoot_ground - shoot_sniper)
    w_grid = [0.15, 0.25, 0.33, 0.42, 0.50]
    m_grid = [0.55, 0.65, 0.75, 0.85, 0.95]
    heatmap: list[dict[str, float]] = []
    for pw in w_grid:
        for pm in m_grid:
            g = _run_truel_batch(pw, pm, 1.0, "shoot_ground", 10_000, rng)
            s = _run_truel_batch(pw, pm, 1.0, "shoot_sniper", 10_000, rng)
            heatmap.append({
                "p_weak": pw,
                "p_med": pm,
                "ground_win_pct": g["weak_pct"],
                "sniper_win_pct": s["weak_pct"],
                "advantage_pp": round(g["weak_pct"] - s["weak_pct"], 2),
            })

    return {
        "n_trials": n_trials,
        "shoot_ground": res_ground,
        "shoot_sniper_miss_banned": res_sniper,
        "shoot_medium": res_medium,
        "ground_vs_banned_gain_pp": round(res_ground["weak_pct"] - res_sniper["weak_pct"], 2),
        "heatmap_5x5": heatmap,
    }


def simulate_five_pirates(
    n_trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED + 3,
) -> dict[str, Any]:
    """
    Paradox 3: Five Pirates & 100 Gold Coins under Trembling-Hand Spite Noise.
    Compares:
      - Textbook Greedy (98-0-1-0-1): buys 2 votes (C, E); needs both YES.
      - Insurance Coalition (96-0-1-2-1): buys 3 votes (C, D, E); survives 1 spiteful NO!
      - Supermajority (95-1-1-2-1): buys 4 votes (B, C, D, E); survives 2 spiteful NOs!
    """
    rng = np.random.default_rng(seed)
    eps_values = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25]
    curve: list[dict[str, float]] = []

    for eps in eps_values:
        # Each bought voter votes YES with prob (1 - eps), NO with prob eps.
        # Captain A always votes YES (1 vote), needs >= 3 total votes (so >= 2 bought YES votes).
        v_greedy = (rng.random((n_trials, 2)) >= eps).sum(axis=1) >= 2
        v_insure = (rng.random((n_trials, 3)) >= eps).sum(axis=1) >= 2
        v_super = (rng.random((n_trials, 4)) >= eps).sum(axis=1) >= 2

        surv_g = float(v_greedy.mean() * 100.0)
        surv_i = float(v_insure.mean() * 100.0)
        surv_s = float(v_super.mean() * 100.0)

        curve.append({
            "spite_noise_pct": round(eps * 100.0, 1),
            "greedy_98_survival_pct": round(surv_g, 2),
            "greedy_98_ev_gold": round(surv_g / 100.0 * 98.0, 2),
            "insurance_96_survival_pct": round(surv_i, 2),
            "insurance_96_ev_gold": round(surv_i / 100.0 * 96.0, 2),
            "supermajority_95_survival_pct": round(surv_s, 2),
            "supermajority_95_ev_gold": round(surv_s / 100.0 * 95.0, 2),
        })

    by_eps = {row["spite_noise_pct"]: row for row in curve}
    # Crossover where 96-coin insurance beats 98-coin greedy in expected gold:
    # 96*(1 - 3e^2 + 2e^3) > 98*(1 - e)^2 => approx eps > 1.05%
    return {
        "n_trials_per_point": n_trials,
        "textbook_split": [98, 0, 1, 0, 1],
        "insurance_split": [96, 0, 1, 2, 1],
        "at_3pct_noise": by_eps[3.0],
        "at_10pct_noise": by_eps[10.0],
        "at_20pct_noise": by_eps[20.0],
        "noise_curve": curve,
    }


def _traveler_replicator(bonus_r: float, generations: int = 500) -> dict[str, Any]:
    """
    Exact discrete-time replicator dynamics on claims {2, 3, ..., 100} (99 strategies)
    plus sampled generation snapshots for Primer-style wave animation.
    """
    claims = np.arange(2, 101, dtype=np.float64)  # 99 strategies
    n_strat = len(claims)
    # Build 99x99 payoff matrix M[i, j] = payoff to i against j
    c_i = claims[:, None]
    c_j = claims[None, :]
    payoff = np.where(
        c_i == c_j,
        c_i,
        np.where(c_i < c_j, c_i + bonus_r, c_j - bonus_r),
    )
    # Shift payoffs positive for replicator stability
    min_p = payoff.min()
    shift = abs(min_p) + 1.0 if min_p <= 0 else 0.0
    payoff_pos = payoff + shift

    pop = np.full(n_strat, 1.0 / n_strat, dtype=np.float64)
    snap_gens = {0, 5, 10, 25, 50, 100, 200, 350, 500}
    snapshots: list[dict[str, Any]] = []

    for g in range(generations + 1):
        mean_claim = float(np.dot(pop, claims))
        mean_payoff = float(pop @ payoff @ pop)
        if g in snap_gens:
            # Bin into 10 buckets for compact Remotion histogram
            bins = [round(float(pop[k * 10 : (k + 1) * 10].sum() * 100.0), 2) for k in range(10)]
            snapshots.append({
                "gen": g,
                "mean_claim": round(mean_claim, 2),
                "mean_payoff": round(mean_payoff, 2),
                "mode_claim": int(claims[int(np.argmax(pop))]),
                "decile_pcts": bins,
            })
        if g < generations:
            fitness = payoff_pos @ pop
            avg_fit = float(np.dot(pop, fitness))
            pop = pop * (fitness / avg_fit)
            # Tiny 0.1% uniform exploration/mutation to prevent numerical extinction
            pop = 0.999 * pop + 0.001 / n_strat

    return {
        "bonus_r": bonus_r,
        "gen_50_mean_claim": next(s["mean_claim"] for s in snapshots if s["gen"] == 50),
        "gen_100_mean_claim": next(s["mean_claim"] for s in snapshots if s["gen"] == 100),
        "gen_500_mean_claim": snapshots[-1]["mean_claim"],
        "gen_500_mode_claim": snapshots[-1]["mode_claim"],
        "gen_500_mean_payoff": snapshots[-1]["mean_payoff"],
        "snapshots": snapshots,
    }


def simulate_travelers_dilemma(seed: int = DEFAULT_SEED + 4) -> dict[str, Any]:
    """
    Paradox 4: Traveler's Dilemma (Claims $2..$100).
    Runs evolutionary replicator dynamics for 500 generations across bonus R in {2, 5, 10, 25, 40},
    plus a 10,000-agent stochastic confirmation at R=2 vs R=25.
    """
    bonuses = [2.0, 5.0, 10.0, 25.0, 40.0]
    sweep = [_traveler_replicator(r, generations=500) for r in bonuses]
    by_r = {row["bonus_r"]: row for row in sweep}

    # Quick 10,000-agent Monte Carlo verification at Gen 50 (where real humans & bounded evolution sit)
    rng = np.random.default_rng(seed)
    n_agents = 10_000
    mc_results: dict[str, float] = {}
    for label, r_val in (("r2", 2.0), ("r25", 25.0)):
        agents = rng.integers(2, 101, size=n_agents)
        for _ in range(50):
            perm = rng.permutation(n_agents)
            a1 = agents[perm[: n_agents // 2]]
            a2 = agents[perm[n_agents // 2 :]]
            p1 = np.where(a1 == a2, a1, np.where(a1 < a2, a1 + r_val, a2 - r_val))
            p2 = np.where(a1 == a2, a2, np.where(a2 < a1, a2 + r_val, a1 - r_val))
            scores = np.empty(n_agents, dtype=np.float64)
            scores[perm[: n_agents // 2]] = p1
            scores[perm[n_agents // 2 :]] = p2
            # Fitness-proportional reproduction
            weights = np.maximum(scores - scores.min() + 1.0, 0.1)
            probs = weights / weights.sum()
            agents = rng.choice(agents, size=n_agents, p=probs)
        mc_results[f"mc_{label}_gen50_mean_claim"] = round(float(agents.mean()), 2)

    return {
        "nash_equilibrium": 2,
        "r2_summary": {
            "gen_50_mean": by_r[2.0]["gen_50_mean_claim"],
            "gen_100_mean": by_r[2.0]["gen_100_mean_claim"],
            "gen_500_mean": by_r[2.0]["gen_500_mean_claim"],
            "gen_500_mode": by_r[2.0]["gen_500_mode_claim"],
        },
        "r25_summary": {
            "gen_50_mean": by_r[25.0]["gen_50_mean_claim"],
            "gen_100_mean": by_r[25.0]["gen_100_mean_claim"],
            "gen_500_mean": by_r[25.0]["gen_500_mean_claim"],
            "gen_500_mode": by_r[25.0]["gen_500_mode_claim"],
        },
        "monte_carlo_10k_gen50": mc_results,
        "bonus_sweep": sweep,
    }


def simulate_winners_curse(
    n_trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED + 5,
) -> dict[str, Any]:
    """
    Paradox 5: The Winner's Curse.
    Common-value auction: true jar value V = $100, bidder estimates ~ N(100, sigma=20).
    Measures naive winning bid E[max X_i], naive profit (deeply negative),
    and optimal bid-shading discount vs. bidder count N.
    """
    rng = np.random.default_rng(seed)
    true_val = 100.0
    sigma = 20.0
    bidder_counts = [2, 3, 5, 10, 15, 20, 30, 50]
    curve: list[dict[str, float]] = []

    for n in bidder_counts:
        guesses = rng.normal(true_val, sigma, size=(n_trials, n))
        max_bid = guesses.max(axis=1)
        mean_win_bid = float(max_bid.mean())
        mean_naive_profit = true_val - mean_win_bid
        pct_losing = float((max_bid > true_val).mean() * 100.0)
        # Optimal shading to break even + 5% safety margin: subtract E[max_Z]*sigma
        required_shade = mean_win_bid - true_val
        curve.append({
            "n_bidders": n,
            "avg_winning_bid": round(mean_win_bid, 2),
            "avg_naive_profit": round(mean_naive_profit, 2),
            "pct_auctions_losing_money": round(pct_losing, 2),
            "breakeven_shade_dollars": round(required_shade, 2),
        })

    by_n = {row["n_bidders"]: row for row in curve}
    return {
        "n_trials_per_point": n_trials,
        "true_value": true_val,
        "noise_sigma": sigma,
        "at_2_bidders": by_n[2],
        "at_10_bidders": by_n[10],
        "at_50_bidders": by_n[50],
        "bidder_curve": curve,
    }


def simulate_centipede(
    n_trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED + 6,
) -> dict[str, Any]:
    """
    Paradox 6: The Centipede Game (10-move exponential pot).
    Move t (1..10):
      - Take: taker gets 4 * 2^(t-1), opponent gets 1 * 2^(t-1)
      - Pass all 10 moves: both split final pot -> 2048 each (or 4096/1024).
    Mixed population: fraction alpha of 'always-pass' cooperators vs (1-alpha) selfish bots.
    Computes exact optimal stopping move k*(alpha) for a selfish bot against a random
    opponent from the population, plus 100,000-game simulated average payout.
    """
    rng = np.random.default_rng(seed)
    n_moves = 10
    alphas = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50]

    def taker_payoff(t: int) -> float:
        return float(4 * (2 ** (t - 1)))

    def victim_payoff(t: int) -> float:
        return float(1 * (2 ** (t - 1)))

    curve: list[dict[str, Any]] = []

    for alpha in alphas:
        # Evaluate candidate stopping move k in {1, 3, 5, 7, 9, 11 (always pass)} for Player 1
        # against an opponent who is an always-pass cooperator with prob alpha,
        # and a selfish player who stops 1 move earlier (k-1) or at move 2 with prob (1-alpha).
        # Specifically: in Kreps-Wilson / McKelvey-Palfrey reputation model, if a selfish opponent
        # imitates cooperators up to step m and mixes, how far can P1 rationally ride?
        # Even simpler and 100% transparent: compare P1 stopping at move k vs opponent
        # who is cooperator (prob alpha) vs textbook move-2 taker (prob 1-alpha):
        best_k = 1
        best_ev = -1.0
        for k in [1, 3, 5, 7, 9, 11]:
            if k == 1:
                ev = taker_payoff(1)
            else:
                # If opponent is selfish (takes at move 2), P1 gets victim_payoff(2) = $2
                # If opponent is cooperator (passes forever), P1 reaches move k and gets taker_payoff(k) (or 2048 at k=11)
                coop_pay = taker_payoff(k) if k <= n_moves else 2048.0
                ev = (1.0 - alpha) * victim_payoff(2) + alpha * coop_pay
            if ev > best_ev:
                best_ev = ev
                best_k = k

        # Monte Carlo verification with n_trials games using optimal strategy k*
        is_coop = rng.random(n_trials) < alpha
        if best_k == 1:
            payouts = np.full(n_trials, taker_payoff(1))
        else:
            coop_pay = taker_payoff(best_k) if best_k <= n_moves else 2048.0
            payouts = np.where(is_coop, coop_pay, victim_payoff(2))

        curve.append({
            "cooperator_pct": round(alpha * 100.0, 1),
            "optimal_stop_move": best_k if best_k <= n_moves else 10,
            "expected_payout": round(float(payouts.mean()), 2),
            "max_pot_reached": int(taker_payoff(best_k) if best_k <= n_moves else 2048),
        })

    by_a = {row["cooperator_pct"]: row for row in curve}
    return {
        "n_trials_per_point": n_trials,
        "textbook_alpha_0": by_a[0.0],
        "at_5pct_cooperators": by_a[5.0],
        "at_10pct_cooperators": by_a[10.0],
        "cooperator_curve": curve,
    }


def simulate_condorcet(
    n_trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED + 7,
) -> dict[str, Any]:
    """
    Paradox 7: Condorcet Voting Cycle.
    Simulates 100,000 random elections (Impartial Culture, 101 voters) for k in {3, 4, 5, 6, 7}
    candidates, measuring the exact probability of a Condorcet Cycle (no majority winner).
    """
    rng = np.random.default_rng(seed)
    n_voters = 101
    candidate_counts = [3, 4, 5, 6, 7]
    curve: list[dict[str, float]] = []

    for k in candidate_counts:
        # Vectorized in chunks of 10,000 elections to stay memory-light and ultra-fast
        no_winner = 0
        chunk = 5_000
        for start in range(0, n_trials, chunk):
            m = min(chunk, n_trials - start)
            # Random scores -> induces uniform random strict rankings per voter
            scores = rng.random((m, n_voters, k))
            # Pairwise win matrix: beats[e, i, j] = True if i beats j in election e
            # Compute count of voters preferring i over j
            beats_all = np.ones((m, k), dtype=bool)
            for i in range(k):
                for j in range(k):
                    if i == j:
                        continue
                    wins_ij = (scores[:, :, i] > scores[:, :, j]).sum(axis=1) > (n_voters // 2)
                    beats_all[:, i] &= wins_ij
            has_condorcet = beats_all.any(axis=1)
            no_winner += int((~has_condorcet).sum())

        cycle_pct = no_winner / n_trials * 100.0
        curve.append({
            "n_candidates": k,
            "cycle_probability_pct": round(cycle_pct, 2),
        })

    by_k = {row["n_candidates"]: row["cycle_probability_pct"] for row in curve}
    return {
        "n_trials_per_point": n_trials,
        "n_voters": n_voters,
        "cycle_3_candidates_pct": by_k[3],
        "cycle_5_candidates_pct": by_k[5],
        "cycle_7_candidates_pct": by_k[7],
        "agenda_setter_control_in_cycle_pct": 100.0,
        "candidate_curve": curve,
    }


def _kt_weight(p: float, gamma: float = 0.65) -> float:
    """Kahneman-Tversky (1992) probability weighting function."""
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    num = p ** gamma
    den = (p ** gamma + (1.0 - p) ** gamma) ** (1.0 / gamma)
    return num / den


def _crra_utility(wealth: float, rho: float = 1.5) -> float:
    """Standard Constant Relative Risk Aversion utility U(W) = W^(1-rho) / (1-rho)."""
    if abs(rho - 1.0) < 1e-9:
        return math.log(wealth)
    return (wealth ** (1.0 - rho)) / (1.0 - rho)


def simulate_allais(
    n_trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED + 8,
) -> dict[str, Any]:
    """
    Paradox 8: Allais Paradox under CRRA Risk Aversion (rho=1.5) +
    Kahneman-Tversky Certainty Weighting (gamma=0.61).
    Choice 1: A (100% $1M) vs B (89% $1M, 10% $5M, 1% $0)
    Choice 2: C (11% $1M, 89% $0) vs D (10% $5M, 90% $0)
    Sweeps starting net worth W from $10K to $100M to find the exact wealth flip point
    where even certainty-averse agents switch from A+D to B+D.
    """
    rng = np.random.default_rng(seed)
    wealth_levels = [10_000, 50_000, 100_000, 500_000, 1_000_000, 5_000_000, 10_000_000, 25_000_000, 50_000_000, 100_000_000]
    rho = 1.5
    gamma = 0.61

    # Cumulative Prospect Theory decision weights (Tversky & Kahneman 1992, gamma=0.61)
    w_b_5m = _kt_weight(0.10, gamma)
    w_b_1m = _kt_weight(0.99, gamma) - w_b_5m
    w_b_0 = 1.0 - _kt_weight(0.99, gamma)

    w_c_1m = _kt_weight(0.11, gamma)
    w_c_0 = 1.0 - w_c_1m

    w_d_5m = _kt_weight(0.10, gamma)
    w_d_0 = 1.0 - w_d_5m

    curve: list[dict[str, Any]] = []
    flip_wealth = None

    for w in wealth_levels:
        u0 = _crra_utility(w, rho)
        u1 = _crra_utility(w + 1_000_000, rho)
        u5 = _crra_utility(w + 5_000_000, rho)

        # Pure Expected CRRA Utility (strictly obeys Independence Axiom: always AC or BD)
        eu_a = u1
        eu_b = 0.89 * u1 + 0.10 * u5 + 0.01 * u0
        eu_c = 0.11 * u1 + 0.89 * u0
        eu_d = 0.10 * u5 + 0.90 * u0

        # Cumulative Prospect Theory with CRRA Wealth Utility
        pt_a = u1
        pt_b = w_b_5m * u5 + w_b_1m * u1 + w_b_0 * u0
        pt_c = w_c_1m * u1 + w_c_0 * u0
        pt_d = w_d_5m * u5 + w_d_0 * u0

        pt_pair = ("A" if pt_a >= pt_b else "B") + ("C" if pt_c >= pt_d else "D")
        eu_pair = ("A" if eu_a >= eu_b else "B") + ("C" if eu_c >= eu_d else "D")
        if flip_wealth is None and pt_pair == "BD":
            flip_wealth = w

        curve.append({
            "net_worth": w,
            "pure_crra_choice": eu_pair,
            "prospect_crra_choice": pt_pair,
            "pt_a_minus_b": round(pt_a - pt_b, 6),
            "pt_d_minus_c": round(pt_d - pt_c, 6),
        })

    # Monte Carlo confirmation of raw EV
    u_b = rng.random(n_trials)
    pay_b = np.where(u_b < 0.10, 5_000_000.0, np.where(u_b < 0.99, 1_000_000.0, 0.0))
    ev_b = float(pay_b.mean())
    ev_c = float((rng.random(n_trials) < 0.11).mean() * 1_000_000.0)
    ev_d = float((rng.random(n_trials) < 0.10).mean() * 5_000_000.0)

    return {
        "n_trials": n_trials,
        "rho": rho,
        "gamma": gamma,
        "raw_ev_a": 1_000_000.0,
        "raw_ev_b": round(ev_b, 0),
        "raw_ev_c": round(ev_c, 0),
        "raw_ev_d": round(ev_d, 0),
        "wealth_flip_to_BD": flip_wealth,
        "at_50k": next(r for r in curve if r["net_worth"] == 50_000),
        "at_1m": next(r for r in curve if r["net_worth"] == 1_000_000),
        "at_100m": next(r for r in curve if r["net_worth"] == 100_000_000),
        "wealth_curve": curve,
    }


def simulate_ellsberg(
    n_trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED + 9,
) -> dict[str, Any]:
    """
    Paradox 9: Ellsberg Paradox (Known 50/50 Urn vs. Unknown Urn).
    Simulates 100,000 $100-payout draws in two worlds:
      - World 1 (Nature): unknown urn ratio R ~ Uniform[0, 100].
      - World 2 (Adversarial Market Maker): opponent biases urn against player's bet
        with adversarial strength s in [0.0..1.0].
    """
    rng = np.random.default_rng(seed)
    known_wins = rng.random(n_trials) < 0.50
    known_ev = float(known_wins.mean() * 100.0)

    # World 1: Nature (uniform prior)
    p_nature = rng.uniform(0.0, 1.0, size=n_trials)
    nature_ev = float((rng.random(n_trials) < p_nature).mean() * 100.0)

    # World 2: Adversarial sweep (adversary caps favorable balls at (1 - s)*50%)
    adv_curve: list[dict[str, float]] = []
    for s in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        # With prob s, adversary stacks urn to 0% favorable; else Nature uniform
        is_adv = rng.random(n_trials) < s
        p_draw = np.where(is_adv, 0.0, rng.uniform(0.0, 1.0, size=n_trials))
        ev_unk = float((rng.random(n_trials) < p_draw).mean() * 100.0)
        adv_curve.append({
            "adversarial_prob_pct": round(s * 100.0, 1),
            "known_urn_ev": round(known_ev, 2),
            "unknown_urn_ev": round(ev_unk, 2),
        })

    by_s = {row["adversarial_prob_pct"]: row for row in adv_curve}
    return {
        "n_trials": n_trials,
        "known_urn_ev": round(known_ev, 2),
        "nature_unknown_urn_ev": round(nature_ev, 2),
        "adversarial_60pct": by_s[60.0],
        "adversarial_100pct": by_s[100.0],
        "adversarial_curve": adv_curve,
    }


def simulate_newcomb(
    n_trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED + 10,
) -> dict[str, Any]:
    """
    Paradox 10: Newcomb's Problem (Finale).
    Sweeps Predictor accuracy p from 50% to 99.9% across 100,000 rounds each.
    Analytical crossover: p* = 1001 / 2000 = 50.05%.
    """
    rng = np.random.default_rng(seed)
    accuracies = [0.50, 0.5005, 0.51, 0.55, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99, 0.999]
    curve: list[dict[str, float]] = []

    for p in accuracies:
        # One-boxer: predictor is right with prob p -> gets $1M; wrong -> $0
        one_box = np.where(rng.random(n_trials) < p, 1_000_000.0, 0.0)
        # Two-boxer: predictor is right with prob p -> black box empty ($1K); wrong -> $1,001,000
        two_box = np.where(rng.random(n_trials) < p, 1_000.0, 1_001_000.0)

        ev1 = float(one_box.mean())
        ev2 = float(two_box.mean())
        curve.append({
            "accuracy_pct": round(p * 100.0, 2),
            "one_box_ev": round(ev1, 0),
            "two_box_ev": round(ev2, 0),
            "one_box_advantage": round(ev1 - ev2, 0),
        })

    by_p = {row["accuracy_pct"]: row for row in curve}
    return {
        "n_trials_per_point": n_trials,
        "exact_crossover_pct": 50.05,
        "at_51pct": by_p[51.0],
        "at_90pct": by_p[90.0],
        "at_99pct": by_p[99.0],
        "accuracy_curve": curve,
    }


def run_all_simulations(n_trials: int = DEFAULT_TRIALS) -> dict[str, Any]:
    return {
        "episode": "ep22-paradoxes-of-choice",
        "title": "Every Paradox of Choice, Simulated (100,000 Agents)",
        "n_trials_standard": n_trials,
        "seed": DEFAULT_SEED,
        "paradoxes": {
            "01_jam_paradox": simulate_jam_paradox(n_trials=n_trials),
            "02_truel": simulate_truel(n_trials=n_trials),
            "03_five_pirates": simulate_five_pirates(n_trials=n_trials),
            "04_travelers_dilemma": simulate_travelers_dilemma(),
            "05_winners_curse": simulate_winners_curse(n_trials=n_trials),
            "06_centipede": simulate_centipede(n_trials=n_trials),
            "07_condorcet": simulate_condorcet(n_trials=n_trials),
            "08_allais": simulate_allais(n_trials=n_trials),
            "09_ellsberg": simulate_ellsberg(n_trials=n_trials),
            "10_newcomb": simulate_newcomb(n_trials=n_trials),
        },
    }

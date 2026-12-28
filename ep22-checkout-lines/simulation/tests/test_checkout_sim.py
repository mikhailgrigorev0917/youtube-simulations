"""Unit tests for Ep22 Supermarket Checkout Lines discrete-event simulation
and results.json schema / mathematical invariants.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

SIM_DIR = Path(__file__).resolve().parent.parent
EPISODE_DIR = SIM_DIR.parent
RESULTS_PATH = EPISODE_DIR / "data" / "results.json"

sys.path.insert(0, str(SIM_DIR))

from checkout_sim import (  # noqa: E402
    MEAN_HUMAN_SERVICE_SEC,
    generate_day_shoppers,
    simulate_hybrid_store,
    simulate_independent_lanes,
    simulate_jockeying,
    simulate_sco_bank,
    simulate_serpentine,
    summarize_outcomes,
)


def _sample_day(seed: int = 101, rho: float = 0.80):
    rng = np.random.default_rng(seed)
    rate6 = 6.0 * rho / MEAN_HUMAN_SERVICE_SEC
    return generate_day_shoppers(rng, rate6, warmup_sec=600.0, measure_sec=3600.0)


# ---------------------------------------------------------------------------
# 1. Conservation of Shoppers & Non-Negative Times
# ---------------------------------------------------------------------------

def test_conservation_and_non_negativity():
    shoppers = _sample_day(seed=7, rho=0.82)
    n = len(shoppers)
    assert n > 150

    runs = [
        simulate_independent_lanes(shoppers, 6, "shortest_people")[0],
        simulate_independent_lanes(shoppers, 6, "fewest_items")[0],
        simulate_independent_lanes(shoppers, 6, "express_10")[0],
        simulate_jockeying(shoppers, 6)[0],
        simulate_serpentine(shoppers, 6)[0],
        simulate_sco_bank(shoppers, 9, 1, 0.18)[0],
        simulate_hybrid_store(shoppers, 4, 6, 1, 0.18)[0],
    ]

    expected_ids = [s.shopper_id for s in shoppers]
    for outs in runs:
        assert len(outs) == n
        assert [o.shopper_id for o in outs] == expected_ids
        for o in outs:
            assert o.wait_time >= -1e-9
            assert o.service_time > 0.0
            assert o.total_time == pytest.approx(o.wait_time + o.service_time, abs=1e-6)


# ---------------------------------------------------------------------------
# 2. Strict Determinism (Seeded Reproducibility)
# ---------------------------------------------------------------------------

def test_strict_determinism():
    s1 = _sample_day(seed=999, rho=0.85)
    s2 = _sample_day(seed=999, rho=0.85)
    assert s1 == s2

    o1_mp, _ = simulate_independent_lanes(s1, 6, "shortest_people")
    o2_mp, _ = simulate_independent_lanes(s2, 6, "shortest_people")
    assert [o.wait_time for o in o1_mp] == [o.wait_time for o in o2_mp]

    o1_sco, d1, _ = simulate_sco_bank(s1, 9, 1, 0.18)
    o2_sco, d2, _ = simulate_sco_bank(s2, 9, 1, 0.18)
    assert [o.total_time for o in o1_sco] == [o.total_time for o in o2_sco]
    assert d1 == d2


# ---------------------------------------------------------------------------
# 3. Queueing Theory Invariants (Pooling Monotonicity & M/M/c Sanity)
# ---------------------------------------------------------------------------

def test_serpentine_dominates_independent_multi_lane():
    """Single shared serpentine queue (G/G/6) must strictly beat 6 independent
    shortest-people lanes on mean wait and p95 tail wait under paired arrivals.
    """
    rng = np.random.default_rng(42)
    rate6 = 6.0 * 0.85 / MEAN_HUMAN_SERVICE_SEC
    mp_all, sp_all, mi_all = [], [], []
    for _ in range(25):
        sh = generate_day_shoppers(rng, rate6, warmup_sec=600.0, measure_sec=3600.0)
        mp_all.extend(simulate_independent_lanes(sh, 6, "shortest_people")[0])
        mi_all.extend(simulate_independent_lanes(sh, 6, "fewest_items")[0])
        sp_all.extend(simulate_serpentine(sh, 6)[0])

    s_mp = summarize_outcomes(mp_all)
    s_mi = summarize_outcomes(mi_all)
    s_sp = summarize_outcomes(sp_all)

    assert s_sp["mean_wait_sec"] < s_mp["mean_wait_sec"]
    assert s_sp["p95_wait_sec"] < s_mp["p95_wait_sec"]
    assert s_mi["mean_wait_sec"] < s_mp["mean_wait_sec"]


def test_sco_degradation_with_interventions():
    """Higher SCO intervention rate must strictly increase mean wait, total time,
    attendant utilization, and mean locked kiosks on identical arrivals.
    """
    rng = np.random.default_rng(77)
    rate6 = 6.0 * 0.85 / MEAN_HUMAN_SERVICE_SEC
    sh = generate_day_shoppers(rng, rate6, warmup_sec=900.0, measure_sec=7200.0)

    o0, d0, _ = simulate_sco_bank(sh, 9, 1, 0.0, warmup_sec=900.0, measure_sec=7200.0)
    o18, d18, _ = simulate_sco_bank(sh, 9, 1, 0.18, warmup_sec=900.0, measure_sec=7200.0)
    o30, d30, _ = simulate_sco_bank(sh, 9, 1, 0.30, warmup_sec=900.0, measure_sec=7200.0)

    s0, s18, s30 = summarize_outcomes(o0), summarize_outcomes(o18), summarize_outcomes(o30)

    assert d0.attendant_utilization == pytest.approx(0.0, abs=1e-9)
    assert d0.mean_locked_kiosks == pytest.approx(0.0, abs=1e-9)
    assert s0["mean_wait_sec"] < s18["mean_wait_sec"] < s30["mean_wait_sec"]
    assert s0["mean_total_sec"] < s18["mean_total_sec"] < s30["mean_total_sec"]
    assert d0.attendant_utilization < d18.attendant_utilization < d30.attendant_utilization


def test_neighbor_lane_math_and_inspection_paradox():
    """Verify neighbor-lane illusion probabilities are bounded and realistic,
    and duration-weighted items strictly exceed unweighted mean items.
    """
    rng = np.random.default_rng(123)
    rate6 = 6.0 * 0.85 / MEAN_HUMAN_SERVICE_SEC
    mp_all = []
    for _ in range(30):
        sh = generate_day_shoppers(rng, rate6, warmup_sec=600.0, measure_sec=3600.0)
        mp_all.extend(simulate_independent_lanes(sh, 6, "shortest_people")[0])

    m = [o for o in mp_all if o.is_measured]
    waited = [o for o in m if o.had_neighbor]
    tied_interior = [o for o in m if o.neighbor_tied_headcount and 0 < o.lane_id < 5]

    p_any_other = np.mean([o.any_other_lane_faster for o in waited])
    p_tied_int = np.mean([o.neighbor_tied_was_faster for o in tied_interior])

    assert 0.55 < p_any_other < 0.85
    assert 0.45 < p_tied_int < 0.75

    unweighted_items = np.mean([o.items for o in m])
    in_serv_items = np.mean([o.in_service_items_ahead for o in m if o.in_service_items_ahead is not None])
    assert in_serv_items > unweighted_items * 1.15


# ---------------------------------------------------------------------------
# 4. results.json Schema & Curve Density (>= 120 points) Verification
# ---------------------------------------------------------------------------

def test_results_json_schema_and_curve_lengths():
    assert RESULTS_PATH.exists(), f"Missing {RESULTS_PATH} — run run_experiments.py first"
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Required top-level sections
    required_keys = [
        "metadata",
        "basket_distribution",
        "benchmark_6lane_rush_hour",
        "equal_labor_5staff",
        "neighbor_lane_illusion",
        "utilization_sweep",
        "pod_utilization_sweep",
        "intervention_sweep",
        "wait_time_cdf",
        "rush_hour_timeline",
        "micro_example",
    ]
    for k in required_keys:
        assert k in data, f"Missing key: {k}"

    # >= 100,000 paired shoppers in main benchmark
    assert data["metadata"]["n_measured_shoppers"] >= 100_000

    # All visualization curves MUST have >= 120 points for Remotion Hermite splines
    for curve_key in [
        "utilization_sweep",
        "pod_utilization_sweep",
        "intervention_sweep",
        "wait_time_cdf",
        "rush_hour_timeline",
    ]:
        assert len(data[curve_key]) >= 120, f"{curve_key} has only {len(data[curve_key])} points (< 120)"

    # Key benchmark policies present and consistent
    bm = data["benchmark_6lane_rush_hour"]
    for p in [
        "multi_shortest_people",
        "multi_fewest_items",
        "multi_jockeying",
        "serpentine_single",
        "express_lane_10",
        "sco_9kiosk_zero_int",
        "sco_9kiosk_18pct",
        "hybrid_4cash_6sco",
    ]:
        assert p in bm
        assert bm[p]["n_shoppers"] == data["metadata"]["n_measured_shoppers"]

    # Serpentine beats multi-shortest-people; SCO 18% worse than SCO 0%
    assert bm["serpentine_single"]["mean_wait_sec"] < bm["multi_shortest_people"]["mean_wait_sec"]
    assert bm["serpentine_single"]["p95_wait_sec"] < bm["multi_shortest_people"]["p95_wait_sec"]
    assert bm["sco_9kiosk_18pct"]["mean_wait_sec"] > bm["sco_9kiosk_zero_int"]["mean_wait_sec"]

    # Express lane hurts regular baskets vs multi_shortest_people
    assert bm["express_lane_10"]["small_basket_mean_wait_sec"] < bm["multi_shortest_people"]["small_basket_mean_wait_sec"]
    assert bm["express_lane_10"]["regular_basket_mean_wait_sec"] > bm["multi_shortest_people"]["regular_basket_mean_wait_sec"]

    # Inspection paradox verified
    bd = data["basket_distribution"]
    assert bd["duration_weighted_mean_items"] > bd["unweighted_mean_items"] * 1.4
    assert bd["mega_cart_cashier_time_pct"] > bd["pct_mega_ge35"] * 1.5

    # Micro-example sanity
    me = data["micro_example"]
    assert me["items"] == 8
    assert me["multi_shortest_people"]["wait_sec"] > me["serpentine_single"]["wait_sec"]
    assert me["sco_9kiosk_18pct"]["intervention_triggered"] is True

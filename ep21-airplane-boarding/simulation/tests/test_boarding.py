"""Unit and integration tests for Ep 21 Airplane Boarding simulation."""

from __future__ import annotations

import json
from pathlib import Path
import random
import statistics
import sys

import pytest

EPISODE_DIR = Path(__file__).resolve().parent.parent.parent
if str(EPISODE_DIR) not in sys.path:
    sys.path.insert(0, str(EPISODE_DIR))

from simulation.cabin import CabinConfig, generate_passengers, simulate_boarding
from simulation.policies import (
    POLICY_NAMES,
    apply_family_groups,
    apply_non_compliance,
    order_passengers,
)

RESULTS_PATH = EPISODE_DIR / "data" / "results.json"


# ---------------------------------------------------------------------------
# 1. Passenger conservation, no deadlocks, and determinism
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("policy", POLICY_NAMES)
def test_conservation_and_no_deadlock(policy: str) -> None:
    """Every policy seats all 180 unique passengers without deadlocks."""
    cfg = CabinConfig()
    pax = generate_passengers(cfg, random.Random(101))
    ordered = order_passengers(pax, policy, random.Random(202), cfg.num_rows)

    assert len(ordered) == 180
    assert len({p.pax_id for p in ordered}) == 180
    assert len({(p.row, p.seat) for p in ordered}) == 180

    res = simulate_boarding(ordered, cfg)
    assert res.total_seated == 180
    assert res.total_time_sec < cfg.max_ticks
    assert res.seated_curve[0] == 0
    assert res.seated_curve[-1] == 180
    # Seated count must be monotonically non-decreasing
    for i in range(1, len(res.seated_curve)):
        assert res.seated_curve[i] >= res.seated_curve[i - 1]


def test_determinism_fixed_seed() -> None:
    """Identical seeds produce bit-for-bit identical simulation trajectories."""
    cfg = CabinConfig()
    for policy in ("back_to_front", "random", "steffen_optimal"):
        pax1 = generate_passengers(cfg, random.Random(777))
        q1 = order_passengers(pax1, policy, random.Random(888), cfg.num_rows)
        r1 = simulate_boarding(q1, cfg)

        pax2 = generate_passengers(cfg, random.Random(777))
        q2 = order_passengers(pax2, policy, random.Random(888), cfg.num_rows)
        r2 = simulate_boarding(q2, cfg)

        assert r1.total_time_sec == r2.total_time_sec
        assert r1.seat_shuffles == r2.seat_shuffles
        assert r1.bin_overflows == r2.bin_overflows
        assert r1.seated_curve == r2.seated_curve
        assert r1.aisle_jam_curve == r2.aisle_jam_curve


def test_perturbations_preserve_all_passengers() -> None:
    """Family groups and non-compliance layers never drop or duplicate passengers."""
    cfg = CabinConfig()
    pax = generate_passengers(cfg, random.Random(123))
    q = order_passengers(pax, "steffen_optimal", random.Random(456), cfg.num_rows)
    q_grp = apply_family_groups(q, 0.40, random.Random(789))
    q_both = apply_non_compliance(q_grp, 0.30, random.Random(999))

    assert len(q_grp) == 180
    assert len({p.pax_id for p in q_grp}) == 180
    assert len(q_both) == 180
    assert len({p.pax_id for p in q_both}) == 180

    res = simulate_boarding(q_both, cfg)
    assert res.total_seated == 180


# ---------------------------------------------------------------------------
# 2. Physical & mathematical ordering invariants
# ---------------------------------------------------------------------------

def test_zero_seat_shuffles_for_outside_in_policies() -> None:
    """WilMA, Reverse Pyramid, and Steffen have strictly 0 seat shuffles at 0% non-compliance."""
    cfg = CabinConfig()
    for policy in ("wilma", "reverse_pyramid", "steffen_optimal"):
        for seed in range(5):
            pax = generate_passengers(cfg, random.Random(10 + seed))
            q = order_passengers(pax, policy, random.Random(20 + seed), cfg.num_rows)
            res = simulate_boarding(q, cfg)
            assert res.seat_shuffles == 0, f"{policy} had {res.seat_shuffles} shuffles!"


def test_policy_speed_hierarchy() -> None:
    """Verify core empirical ordering: Front-to-Back > Back-to-Front > Random > WilMA > Steffen."""
    cfg = CabinConfig()
    n_trials = 20
    means = {}
    for policy in ("front_to_back", "back_to_front", "random", "wilma", "steffen_optimal"):
        times = []
        for i in range(n_trials):
            pax = generate_passengers(cfg, random.Random(500 + i))
            q = order_passengers(pax, policy, random.Random(600 + i), cfg.num_rows)
            times.append(simulate_boarding(q, cfg).total_time_sec)
        means[policy] = statistics.mean(times)

    assert means["front_to_back"] > means["back_to_front"]
    assert means["back_to_front"] > means["random"]
    assert means["random"] > means["wilma"]
    assert means["wilma"] > means["steffen_optimal"]


def test_midpoint_rehook_stress_invariants() -> None:
    """Steffen degrades sharply under groups/non-compliance; carry-on load drives overflows."""
    cfg = CabinConfig()
    n_trials = 20

    stf_ideal = []
    stf_stressed = []
    btf_ideal = []
    btf_noncomp = []

    for i in range(n_trials):
        pax = generate_passengers(cfg, random.Random(900 + i))

        q_stf = order_passengers(pax, "steffen_optimal", random.Random(1000 + i), cfg.num_rows)
        stf_ideal.append(simulate_boarding(q_stf, cfg).total_time_sec)

        q_stf_s = apply_family_groups(q_stf, 0.40, random.Random(1100 + i))
        q_stf_s = apply_non_compliance(q_stf_s, 0.30, random.Random(1200 + i))
        stf_stressed.append(simulate_boarding(q_stf_s, cfg).total_time_sec)

        q_btf = order_passengers(pax, "back_to_front", random.Random(1300 + i), cfg.num_rows)
        btf_ideal.append(simulate_boarding(q_btf, cfg).total_time_sec)

        q_btf_nc = apply_non_compliance(q_btf, 0.40, random.Random(1400 + i))
        btf_noncomp.append(simulate_boarding(q_btf_nc, cfg).total_time_sec)

    # Steffen degrades by >30% under real-world family + priority stress
    assert statistics.mean(stf_stressed) > statistics.mean(stf_ideal) * 1.30
    # Paradox: Back-to-Front actually speeds up when 40% ignore zones
    assert statistics.mean(btf_noncomp) < statistics.mean(btf_ideal)

    # Carry-on load: 100% carry-on produces far more overflows and slower boarding than 0%
    cfg_0 = CabinConfig(carry_on_fraction=0.0)
    cfg_100 = CabinConfig(carry_on_fraction=1.0)
    r0 = simulate_boarding(
        order_passengers(generate_passengers(cfg_0, random.Random(42)), "random", random.Random(43)),
        cfg_0,
    )
    r100 = simulate_boarding(
        order_passengers(generate_passengers(cfg_100, random.Random(42)), "random", random.Random(43)),
        cfg_100,
    )
    assert r0.bin_overflows == 0
    assert r100.bin_overflows > 40
    assert r100.total_time_sec > r0.total_time_sec * 1.8


# ---------------------------------------------------------------------------
# 3. Exported results.json schema & >=120-point curve density
# ---------------------------------------------------------------------------

def test_results_json_schema_and_density() -> None:
    """Validate exported data/results.json exists, has >=120-pt curves, and coherent stats."""
    assert RESULTS_PATH.exists(), f"Missing {RESULTS_PATH}. Run simulation/run_experiments.py first."
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 1. Baseline summary
    summary = data["baseline_summary"]
    for p in POLICY_NAMES:
        assert p in summary
        for key in (
            "mean_sec",
            "p50_sec",
            "p95_sec",
            "std_sec",
            "aisle_block_pct",
            "seat_shuffles_mean",
            "parallel_stowers_mean",
            "speedup_vs_btf",
        ):
            assert key in summary[p]

    assert summary["back_to_front"]["mean_sec"] > summary["random"]["mean_sec"]
    assert summary["steffen_optimal"]["mean_sec"] < summary["wilma"]["mean_sec"]
    assert summary["wilma"]["seat_shuffles_mean"] == 0.0
    assert summary["steffen_optimal"]["seat_shuffles_mean"] == 0.0

    # 2. Dense time-series curves (>= 120 points)
    ts = data["time_series"]
    assert ts["num_points"] >= 120
    assert len(ts["time_sec"]) == ts["num_points"]
    for p in POLICY_NAMES:
        assert len(ts["policies"][p]["seated_pct"]) == ts["num_points"]
        assert len(ts["policies"][p]["aisle_jam_pct"]) == ts["num_points"]
        assert ts["policies"][p]["seated_pct"][0] == 0.0
        assert ts["policies"][p]["seated_pct"][-1] >= 95.0

    # 3. Stress-test sweeps (>= 120 points each)
    for sweep_key in ("group_fraction_sweep", "carry_on_sweep", "non_compliance_sweep"):
        sw = data["stress_tests"][sweep_key]
        assert sw["num_points"] >= 120
        assert len(sw["x_pct"]) == sw["num_points"]
        for p in ("back_to_front", "random", "wilma", "steffen_optimal"):
            assert len(sw["policies"][p]["mean_sec"]) == sw["num_points"]

    # 4. 2D cabin replays
    replays = data["replays"]
    for rk in ("back_to_front", "random", "steffen_optimal", "steffen_with_families"):
        assert rk in replays
        snaps = replays[rk]["snapshots"]
        assert len(snaps) >= 20
        assert snaps[0]["seated"] == 0
        assert snaps[-1]["seated"] == 180

    # 5. Micro-jam example
    micro = data["micro_jam_example"]
    assert len(micro["back_to_front_frames"]) == 61
    assert len(micro["steffen_frames"]) == 61
    assert micro["btf_peak_blocked_pax"] > micro["steffen_peak_blocked_pax"]
    assert micro["steffen_mean_parallel_stowers"] > micro["btf_mean_parallel_stowers"]

    # 6. Turnaround economics
    econ = data["turnaround_economics"]["vs_back_to_front"]
    for p in ("random", "wilma", "reverse_pyramid", "steffen_optimal"):
        assert econ[p]["ideal_saved_min_per_flight"] > 0
        assert econ[p]["ideal_annual_fleet_conservative_musd"] > 0

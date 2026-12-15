"""Master Monte Carlo experiment runner for Ep 21: Airplane Boarding.

Produces `episodes/ep21-airplane-boarding/data/results.json` as the single
source of truth for the script, fact-checker, and Remotion visualizations.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Dict, List, Sequence, Tuple

# Ensure UTF-8 stdout on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

EPISODE_DIR = Path(__file__).resolve().parent.parent
if str(EPISODE_DIR) not in sys.path:
    sys.path.insert(0, str(EPISODE_DIR))

from simulation.cabin import (
    CabinConfig,
    SimulationResult,
    generate_passengers,
    simulate_boarding,
)
from simulation.policies import (
    POLICY_LABELS,
    POLICY_NAMES,
    apply_family_groups,
    apply_non_compliance,
    order_passengers,
)


def percentile(sorted_vals: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile (p in [0, 100])."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    idx = (p / 100.0) * (n - 1)
    lo = int(math.floor(idx))
    hi = min(lo + 1, n - 1)
    frac = idx - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def pchip_interpolate(xs: Sequence[float], ys: Sequence[float], x_eval: Sequence[float]) -> List[float]:
    """Fritsch-Carlson monotone cubic Hermite interpolation (zero overshoot)."""
    n = len(xs)
    assert n == len(ys) and n >= 2
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    delta = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]

    # Compute tangents m[0..n-1]
    m = [0.0] * n
    m[0] = delta[0]
    m[-1] = delta[-1]
    for i in range(1, n - 1):
        if delta[i - 1] * delta[i] <= 0.0:
            m[i] = 0.0
        else:
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])

    # Evaluate at each x in x_eval
    out: List[float] = []
    seg = 0
    for x in x_eval:
        if x <= xs[0]:
            out.append(float(ys[0]))
            continue
        if x >= xs[-1]:
            out.append(float(ys[-1]))
            continue
        while seg < n - 2 and x > xs[seg + 1]:
            seg += 1
        dx = h[seg]
        t = (x - xs[seg]) / dx
        t2 = t * t
        t3 = t2 * t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + t
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        val = h00 * ys[seg] + h10 * dx * m[seg] + h01 * ys[seg + 1] + h11 * dx * m[seg + 1]
        out.append(float(val))
    return out


def run_baseline_monte_carlo(
    config: CabinConfig,
    n_runs: int = 500,
    base_seed: int = 202601,
) -> Tuple[Dict[str, Dict], Dict[str, List[SimulationResult]]]:
    """Run paired Monte Carlo trials across all 6 policies."""
    raw_results: Dict[str, List[SimulationResult]] = {p: [] for p in POLICY_NAMES}

    for trial in range(n_runs):
        pax_template = generate_passengers(config, random.Random(base_seed + trial))
        for p_idx, policy in enumerate(POLICY_NAMES):
            # Paired luggage draws; deterministic per-(trial, policy) queue shuffle
            q_rng = random.Random(base_seed * 10 + trial * 17 + p_idx)
            ordered = order_passengers(pax_template, policy, q_rng, config.num_rows)
            res = simulate_boarding(ordered, config, record_snapshots=False)
            raw_results[policy].append(res)

    btf_mean = statistics.mean(r.total_time_sec for r in raw_results["back_to_front"])

    summaries: Dict[str, Dict] = {}
    for policy in POLICY_NAMES:
        runs = raw_results[policy]
        times = sorted(r.total_time_sec for r in runs)
        mean_sec = statistics.mean(times)
        std_sec = statistics.stdev(times) if len(times) > 1 else 0.0
        p50_sec = percentile(times, 50.0)
        p95_sec = percentile(times, 95.0)
        aisle_block_pct = statistics.mean(r.aisle_block_pct for r in runs)
        seat_shuffles_mean = statistics.mean(r.seat_shuffles for r in runs)
        bin_overflows_mean = statistics.mean(r.bin_overflows for r in runs)
        parallel_stowers_mean = statistics.mean(r.parallel_stowers_mean for r in runs)
        speedup_vs_btf = btf_mean / mean_sec if mean_sec > 0 else 1.0
        time_saved_sec = btf_mean - mean_sec

        summaries[policy] = {
            "label": POLICY_LABELS[policy],
            "n_runs": n_runs,
            "mean_sec": round(mean_sec, 1),
            "mean_min": round(mean_sec / 60.0, 2),
            "p50_sec": round(p50_sec, 1),
            "p95_sec": round(p95_sec, 1),
            "std_sec": round(std_sec, 1),
            "aisle_block_pct": round(aisle_block_pct, 1),
            "seat_shuffles_mean": round(seat_shuffles_mean, 1),
            "bin_overflows_mean": round(bin_overflows_mean, 1),
            "parallel_stowers_mean": round(parallel_stowers_mean, 2),
            "speedup_vs_btf": round(speedup_vs_btf, 2),
            "time_saved_vs_btf_sec": round(time_saved_sec, 1),
            "time_saved_vs_btf_min": round(time_saved_sec / 60.0, 2),
        }

    return summaries, raw_results


def build_dense_time_series(
    raw_results: Dict[str, List[SimulationResult]],
    config: CabinConfig,
    num_points: int = 150,
) -> Dict:
    """Build 150-point mean seated-% and aisle-jam-% curves on a shared time grid."""
    n_pax = config.num_rows * config.seats_per_row
    max_t = max(
        percentile(sorted(r.total_time_sec for r in runs), 95.0)
        for runs in raw_results.values()
    )
    t_max = int(math.ceil(max_t / 30.0) * 30)
    time_sec = [round(t_max * i / (num_points - 1), 1) for i in range(num_points)]

    curves: Dict[str, Dict[str, List[float]]] = {}
    for policy, runs in raw_results.items():
        n_runs = len(runs)
        seated_pct_pts: List[float] = []
        aisle_jam_pct_pts: List[float] = []
        active_stowers_pts: List[float] = []

        for t_val in time_sec:
            t_idx = int(round(t_val))
            s_sum = 0.0
            j_sum = 0.0
            st_sum = 0.0
            for r in runs:
                if t_idx < len(r.seated_curve):
                    s_sum += r.seated_curve[t_idx]
                    j_sum += r.aisle_jam_curve[t_idx]
                    st_sum += r.active_stowers_curve[t_idx]
                else:
                    s_sum += n_pax
                    # Finished boarding -> 0 jammed, 0 stowing
            seated_pct_pts.append(round(100.0 * (s_sum / n_runs) / n_pax, 2))
            aisle_jam_pct_pts.append(round(100.0 * (j_sum / n_runs) / config.num_rows, 2))
            active_stowers_pts.append(round(st_sum / n_runs, 2))

        curves[policy] = {
            "seated_pct": seated_pct_pts,
            "aisle_jam_pct": aisle_jam_pct_pts,
            "active_stowers": active_stowers_pts,
        }

    return {
        "num_points": num_points,
        "t_max_sec": t_max,
        "time_sec": time_sec,
        "policies": curves,
    }


def run_stress_sweep(
    sweep_name: str,
    x_sim_grid: List[float],
    x_dense_grid: List[float],
    policies: Sequence[str],
    base_config: CabinConfig,
    n_runs_per_point: int = 60,
    base_seed: int = 500000,
) -> Dict:
    """Run a parameter sweep and smooth to >=120 points with PCHIP (zero overshoot)."""
    sim_means: Dict[str, List[float]] = {p: [] for p in policies}
    sim_shuffles: Dict[str, List[float]] = {p: [] for p in policies}
    sim_overflows: List[float] = []

    for g_idx, x_val in enumerate(x_sim_grid):
        cfg = (
            CabinConfig(carry_on_fraction=x_val)
            if sweep_name == "carry_on_fraction"
            else base_config
        )
        point_times: Dict[str, List[int]] = {p: [] for p in policies}
        point_shuf: Dict[str, List[int]] = {p: [] for p in policies}
        point_ovf: List[int] = []

        for trial in range(n_runs_per_point):
            seed_t = base_seed + g_idx * 1000 + trial
            pax = generate_passengers(cfg, random.Random(seed_t))
            for p_idx, policy in enumerate(policies):
                q = order_passengers(pax, policy, random.Random(seed_t * 3 + p_idx), cfg.num_rows)
                if sweep_name == "group_fraction":
                    q = apply_family_groups(q, x_val, random.Random(seed_t * 5 + p_idx))
                elif sweep_name == "non_compliance":
                    q = apply_non_compliance(q, x_val, random.Random(seed_t * 7 + p_idx))
                res = simulate_boarding(q, cfg, record_snapshots=False)
                point_times[policy].append(res.total_time_sec)
                point_shuf[policy].append(res.seat_shuffles)
                if policy == "random":
                    point_ovf.append(res.bin_overflows)

        for policy in policies:
            sim_means[policy].append(statistics.mean(point_times[policy]))
            sim_shuffles[policy].append(statistics.mean(point_shuf[policy]))
        sim_overflows.append(statistics.mean(point_ovf) if point_ovf else 0.0)

    dense_policies: Dict[str, Dict[str, List[float]]] = {}
    for policy in policies:
        dense_sec = pchip_interpolate(x_sim_grid, sim_means[policy], x_dense_grid)
        dense_shuf = pchip_interpolate(x_sim_grid, sim_shuffles[policy], x_dense_grid)
        dense_policies[policy] = {
            "mean_sec": [round(v, 1) for v in dense_sec],
            "mean_min": [round(v / 60.0, 2) for v in dense_sec],
            "seat_shuffles_mean": [round(max(0.0, v), 1) for v in dense_shuf],
        }

    out = {
        "parameter": sweep_name,
        "num_points": len(x_dense_grid),
        "n_runs_per_sim_point": n_runs_per_point,
        "x_pct": [round(x * 100.0, 2) for x in x_dense_grid],
        "policies": dense_policies,
    }
    if sweep_name == "carry_on_fraction":
        dense_ovf = pchip_interpolate(x_sim_grid, sim_overflows, x_dense_grid)
        out["bin_overflows_mean"] = [round(max(0.0, v), 1) for v in dense_ovf]
    return out


def run_combined_real_world_stress(
    config: CabinConfig,
    group_fraction: float = 0.35,
    non_compliance_fraction: float = 0.25,
    n_runs: int = 200,
    base_seed: int = 800000,
) -> Dict:
    """Head-to-head real-world airport stress test (35% families + 25% priority/non-compliance)."""
    summaries: Dict[str, Dict] = {}
    for p_idx, policy in enumerate(POLICY_NAMES):
        times: List[int] = []
        shuffles: List[int] = []
        blocks: List[float] = []
        for trial in range(n_runs):
            pax = generate_passengers(config, random.Random(base_seed + trial))
            q = order_passengers(pax, policy, random.Random(base_seed * 3 + trial * 13 + p_idx), config.num_rows)
            q = apply_family_groups(q, group_fraction, random.Random(base_seed * 5 + trial * 13 + p_idx))
            q = apply_non_compliance(q, non_compliance_fraction, random.Random(base_seed * 7 + trial * 13 + p_idx))
            res = simulate_boarding(q, config, record_snapshots=False)
            times.append(res.total_time_sec)
            shuffles.append(res.seat_shuffles)
            blocks.append(res.aisle_block_pct)
        times_sorted = sorted(times)
        mean_sec = statistics.mean(times)
        summaries[policy] = {
            "label": POLICY_LABELS[policy],
            "mean_sec": round(mean_sec, 1),
            "mean_min": round(mean_sec / 60.0, 2),
            "p50_sec": round(percentile(times_sorted, 50.0), 1),
            "p95_sec": round(percentile(times_sorted, 95.0), 1),
            "seat_shuffles_mean": round(statistics.mean(shuffles), 1),
            "aisle_block_pct": round(statistics.mean(blocks), 1),
        }

    return {
        "group_fraction_pct": int(round(group_fraction * 100)),
        "non_compliance_pct": int(round(non_compliance_fraction * 100)),
        "n_runs": n_runs,
        "policies": summaries,
    }


def generate_replays(config: CabinConfig, baseline_summaries: Dict[str, Dict]) -> Dict[str, Dict]:
    """Generate 4 representative 2D cabin replay sequences (sampled every 5s)."""
    replays: Dict[str, Dict] = {}
    targets = [
        ("back_to_front", "back_to_front", 0.0, 0.0, baseline_summaries["back_to_front"]["p50_sec"]),
        ("random", "random", 0.0, 0.0, baseline_summaries["random"]["p50_sec"]),
        ("steffen_optimal", "steffen_optimal", 0.0, 0.0, baseline_summaries["steffen_optimal"]["p50_sec"]),
        ("steffen_with_families", "steffen_optimal", 0.35, 0.25, 950.0),
    ]

    for key, policy, gf, nc, target_sec in targets:
        best_res: SimulationResult | None = None
        best_diff = 1e9
        best_seed = 42
        # Pick a deterministic seed whose runtime sits right near the median
        for cand_seed in range(42, 72):
            pax = generate_passengers(config, random.Random(cand_seed))
            q = order_passengers(pax, policy, random.Random(cand_seed + 1000), config.num_rows)
            if gf > 0:
                q = apply_family_groups(q, gf, random.Random(cand_seed + 2000))
            if nc > 0:
                q = apply_non_compliance(q, nc, random.Random(cand_seed + 3000))
            res = simulate_boarding(q, config, record_snapshots=True, snapshot_interval=5)
            diff = abs(res.total_time_sec - target_sec)
            if diff < best_diff:
                best_diff = diff
                best_res = res
                best_seed = cand_seed

        assert best_res is not None and best_res.snapshots is not None
        replays[key] = {
            "policy": policy,
            "group_fraction_pct": int(round(gf * 100)),
            "non_compliance_pct": int(round(nc * 100)),
            "seed": best_seed,
            "total_time_sec": best_res.total_time_sec,
            "seat_shuffles": best_res.seat_shuffles,
            "aisle_block_pct": round(best_res.aisle_block_pct, 1),
            "parallel_stowers_mean": round(best_res.parallel_stowers_mean, 2),
            "snapshot_interval_sec": 5,
            "agent_schema": ["pax_id", "curr_row", "target_row", "seat", "state(W|B|S|D)"],
            "snapshots": best_res.snapshots,
        }

    return replays


def generate_micro_jam_example(config: CabinConfig, seed: int = 42) -> Dict:
    """Extract a clean 60-second micro-example comparing Back-to-Front vs Steffen.

    Uses the exact same passenger luggage draws (seed=42) and records every
    1-second tick from t=40 to t=100 to show a single rear-zone bag-stower
    freezing the aisle in Back-to-Front vs simultaneous parallel stowing in Steffen.
    """
    t_start, t_end = 40, 100

    pax = generate_passengers(config, random.Random(seed))

    q_btf = order_passengers(pax, "back_to_front", random.Random(seed + 1000), config.num_rows)
    res_btf = simulate_boarding(q_btf, config, record_snapshots=True, snapshot_interval=1)

    q_stf = order_passengers(pax, "steffen_optimal", random.Random(seed + 1000), config.num_rows)
    res_stf = simulate_boarding(q_stf, config, record_snapshots=True, snapshot_interval=1)

    assert res_btf.snapshots is not None and res_stf.snapshots is not None

    btf_window = [s for s in res_btf.snapshots if t_start <= s["t"] <= t_end]
    stf_window = [s for s in res_stf.snapshots if t_start <= s["t"] <= t_end]

    # Identify the primary jam-triggering stower in Back-to-Front at peak jam tick
    btf_jam_counts = [res_btf.aisle_jam_curve[t] for t in range(t_start, t_end + 1)]
    stf_jam_counts = [res_stf.aisle_jam_curve[t] for t in range(t_start, t_end + 1)]
    btf_stower_counts = [res_btf.active_stowers_curve[t] for t in range(t_start, t_end + 1)]
    stf_stower_counts = [res_stf.active_stowers_curve[t] for t in range(t_start, t_end + 1)]

    peak_offset = btf_jam_counts.index(max(btf_jam_counts))
    peak_tick = t_start + peak_offset
    peak_snap = btf_window[peak_offset]
    # Find frontmost stower ('S') in peak_snap causing the queue behind them
    stowers_at_peak = [a for a in peak_snap["agents"] if a[4] == "S"]
    stowers_at_peak.sort(key=lambda a: a[1])  # Lowest row number = frontmost blocker
    blocker = stowers_at_peak[0] if stowers_at_peak else [0, 26, 26, "C", "S"]
    blocker_pax = next((p for p in pax if p.pax_id == blocker[0]), pax[0])

    return {
        "seed": seed,
        "window_start_sec": t_start,
        "window_end_sec": t_end,
        "peak_jam_tick_sec": peak_tick,
        "btf_blocker_pax_id": blocker_pax.pax_id,
        "btf_blocker_seat": f"{blocker_pax.row}{blocker_pax.seat}",
        "btf_blocker_row": blocker_pax.row,
        "btf_blocker_stow_sec": blocker_pax.stow_sec,
        "btf_peak_blocked_pax": max(btf_jam_counts),
        "btf_mean_blocked_pax": round(statistics.mean(btf_jam_counts), 1),
        "btf_mean_parallel_stowers": round(statistics.mean(btf_stower_counts), 2),
        "btf_seated_in_window": btf_window[-1]["seated"] - btf_window[0]["seated"],
        "steffen_peak_blocked_pax": max(stf_jam_counts),
        "steffen_mean_blocked_pax": round(statistics.mean(stf_jam_counts), 1),
        "steffen_mean_parallel_stowers": round(statistics.mean(stf_stower_counts), 2),
        "steffen_peak_parallel_stowers": max(stf_stower_counts),
        "steffen_seated_in_window": stf_window[-1]["seated"] - stf_window[0]["seated"],
        "back_to_front_frames": btf_window,
        "steffen_frames": stf_window,
    }


def compute_turnaround_economics(
    baseline_summaries: Dict[str, Dict],
    real_world_stress: Dict,
) -> Dict:
    """Compute per-flight and annual 100-plane fleet savings."""
    fleet_size = 100
    legs_per_day = 5
    days_per_year = 365
    annual_flights = fleet_size * legs_per_day * days_per_year  # 182,500

    # Published industry cost benchmarks
    gate_cost_conservative_usd_min = 50.00   # Marginal gate turnaround (aligned with EUROCONTROL €45/min)
    a4a_direct_block_2025_usd_min = 98.41    # Airlines for America (DOT Form 41, 2025)
    a4a_direct_block_2024_usd_min = 100.76   # Airlines for America (DOT Form 41, 2024)

    btf_ideal_min = baseline_summaries["back_to_front"]["mean_min"]
    btf_real_min = real_world_stress["policies"]["back_to_front"]["mean_min"]

    comparisons = {}
    for policy in ("random", "wilma", "reverse_pyramid", "steffen_optimal"):
        saved_ideal_min = round(btf_ideal_min - baseline_summaries[policy]["mean_min"], 2)
        saved_real_min = round(btf_real_min - real_world_stress["policies"][policy]["mean_min"], 2)
        comparisons[policy] = {
            "label": POLICY_LABELS[policy],
            "ideal_saved_min_per_flight": saved_ideal_min,
            "ideal_per_flight_conservative_usd": round(saved_ideal_min * gate_cost_conservative_usd_min, 0),
            "ideal_per_flight_a4a_usd": round(saved_ideal_min * a4a_direct_block_2025_usd_min, 0),
            "ideal_annual_fleet_conservative_musd": round(
                saved_ideal_min * gate_cost_conservative_usd_min * annual_flights / 1e6, 1
            ),
            "ideal_annual_fleet_a4a_musd": round(
                saved_ideal_min * a4a_direct_block_2025_usd_min * annual_flights / 1e6, 1
            ),
            "real_world_saved_min_per_flight": saved_real_min,
            "real_world_annual_fleet_conservative_musd": round(
                saved_real_min * gate_cost_conservative_usd_min * annual_flights / 1e6, 1
            ),
            "real_world_annual_fleet_a4a_musd": round(
                saved_real_min * a4a_direct_block_2025_usd_min * annual_flights / 1e6, 1
            ),
        }

    return {
        "fleet_assumptions": {
            "narrow_body_aircraft": fleet_size,
            "legs_per_aircraft_per_day": legs_per_day,
            "annual_flights": annual_flights,
            "gate_cost_conservative_usd_per_min": gate_cost_conservative_usd_min,
            "a4a_direct_block_2025_usd_per_min": a4a_direct_block_2025_usd_min,
            "a4a_direct_block_2024_usd_per_min": a4a_direct_block_2024_usd_min,
            "eurocontrol_short_gate_eur_per_min": 45.0,
            "eurocontrol_reactionary_multiplier": 0.80,
        },
        "vs_back_to_front": comparisons,
    }


def main() -> None:
    t0 = time.time()
    config = CabinConfig()
    sweep_policies = ["back_to_front", "random", "wilma", "reverse_pyramid", "steffen_optimal"]

    print("[1/7] Running baseline Monte Carlo (6 policies x 500 paired trials = 3,000 flights)...", flush=True)
    baseline_summaries, raw_results = run_baseline_monte_carlo(config, n_runs=500, base_seed=202601)
    for p in POLICY_NAMES:
        s = baseline_summaries[p]
        print(
            f"      {p:16s} | mean={s['mean_sec']:6.1f}s ({s['mean_min']:5.2f}m) | "
            f"shuf={s['seat_shuffles_mean']:4.1f} | blk={s['aisle_block_pct']:4.1f}% | "
            f"par={s['parallel_stowers_mean']:4.2f} | speedup={s['speedup_vs_btf']:4.2f}x",
            flush=True,
        )

    print("[2/7] Building 150-point dense seated-% and aisle-jam-% time-series curves...", flush=True)
    time_series = build_dense_time_series(raw_results, config, num_points=150)

    print("[3/7] Running Midpoint Re-Hook #1: Group/Family Fraction sweep (0% -> 50%, 121 pts)...", flush=True)
    gf_sim = [round(0.025 * i, 4) for i in range(21)]
    gf_dense = [0.50 * i / 120.0 for i in range(121)]
    group_sweep = run_stress_sweep(
        "group_fraction", gf_sim, gf_dense, sweep_policies, config, n_runs_per_point=60, base_seed=510000
    )

    print("[4/7] Running Midpoint Re-Hook #2: Carry-On Bag Load sweep (0% -> 100%, 121 pts)...", flush=True)
    co_sim = [round(0.05 * i, 4) for i in range(21)]
    co_dense = [1.00 * i / 120.0 for i in range(121)]
    carry_on_sweep = run_stress_sweep(
        "carry_on_fraction", co_sim, co_dense, sweep_policies, config, n_runs_per_point=60, base_seed=610000
    )

    print("[5/7] Running Midpoint Re-Hook #3: Non-Compliance / Priority Zone 1 sweep (0% -> 40%, 121 pts)...", flush=True)
    nc_sim = [round(0.02 * i, 4) for i in range(21)]
    nc_dense = [0.40 * i / 120.0 for i in range(121)]
    non_compliance_sweep = run_stress_sweep(
        "non_compliance", nc_sim, nc_dense, sweep_policies, config, n_runs_per_point=60, base_seed=710000
    )

    print("[6/7] Running Combined Real-World Airport Stress Test + 2D Cabin Replays + Micro-Example...", flush=True)
    real_world_stress = run_combined_real_world_stress(
        config, group_fraction=0.35, non_compliance_fraction=0.25, n_runs=200, base_seed=800000
    )
    replays = generate_replays(config, baseline_summaries)
    micro_jam_example = generate_micro_jam_example(config, seed=42)
    turnaround_economics = compute_turnaround_economics(baseline_summaries, real_world_stress)

    print("[7/7] Writing data/results.json...", flush=True)
    output = {
        "metadata": {
            "episode": "ep21-airplane-boarding",
            "aircraft_model": "Airbus A320 / Boeing 737-800 (30 rows x 6 seats A-F = 180 pax)",
            "calibration": {
                "num_rows": config.num_rows,
                "seats_per_row": config.seats_per_row,
                "total_passengers": config.num_rows * config.seats_per_row,
                "door_headway_sec": config.door_headway_sec,
                "walking_speed_rows_per_sec": 1.0,
                "carry_on_fraction": config.carry_on_fraction,
                "weibull_shape": config.weibull_shape,
                "weibull_scale_sec": config.weibull_scale_sec,
                "bin_capacity_per_side": config.bin_capacity_per_side,
                "total_cabin_bin_capacity": config.num_rows * 2 * config.bin_capacity_per_side,
                "local_overflow_penalty_sec": config.local_overflow_penalty_sec,
                "global_overflow_penalty_sec": config.global_overflow_penalty_sec,
                "seat_entry_base_sec": config.seat_entry_base_sec,
                "shuffle_1_pax_sec": config.shuffle_1_pax_sec,
                "shuffle_2_pax_sec": config.shuffle_2_pax_sec,
            },
            "sources": [
                "Steffen, J. H. (2008). Optimal boarding method for airline passengers. Journal of Air Transport Management, 14(3), 146-150.",
                "Schultz, M. (2018). Field Trial Measurements to Validate a Stochastic Aircraft Boarding Model. Aerospace, 5(1), 27.",
                "Airlines for America (A4A) / U.S. DOT Form 41 (2024-2025): Direct aircraft block operating cost $100.76/min (2024), $98.41/min (2025).",
                "EUROCONTROL / University of Westminster: At-gate short delay cost EUR 45/min; reactionary delay multiplier 0.79-0.82.",
            ],
        },
        "baseline_summary": baseline_summaries,
        "time_series": time_series,
        "stress_tests": {
            "group_fraction_sweep": group_sweep,
            "carry_on_sweep": carry_on_sweep,
            "non_compliance_sweep": non_compliance_sweep,
            "combined_real_world": real_world_stress,
        },
        "replays": replays,
        "micro_jam_example": micro_jam_example,
        "turnaround_economics": turnaround_economics,
    }

    out_path = EPISODE_DIR / "data" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, separators=(",", ":"))

    elapsed = time.time() - t0
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Done in {elapsed:.1f}s -> {out_path} ({size_mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()

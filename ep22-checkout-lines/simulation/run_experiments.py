"""Run all Ep22 Supermarket Checkout Lines experiments and export results.json.

Single source of truth for script.md, visual_manifest.md, and Remotion scenes.
All visualization curves have >= 120 points for smooth Hermite splines.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

# Ensure UTF-8 stdout on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SCRIPT_DIR = Path(__file__).resolve().parent
EPISODE_DIR = SCRIPT_DIR.parent
DATA_DIR = EPISODE_DIR / "data"
RESULTS_PATH = DATA_DIR / "results.json"

sys.path.insert(0, str(SCRIPT_DIR))

from checkout_sim import (  # noqa: E402
    HUMAN_OVERHEAD_MEAN,
    HUMAN_SEC_PER_ITEM,
    MEAN_HUMAN_SERVICE_SEC,
    QUICK_TRIP_PROB,
    SCO_INTERVENTION_RATE_DEFAULT,
    SCO_OVERHEAD_MEAN,
    SCO_RESOLUTION_MEAN,
    SCO_SEC_PER_ITEM,
    Shopper,
    ShopperOutcome,
    generate_crn_base_stream,
    generate_day_shoppers,
    instantiate_crn_stream,
    simulate_hybrid_store,
    simulate_independent_lanes,
    simulate_jockeying,
    simulate_sco_bank,
    simulate_serpentine,
    summarize_outcomes,
)


SEED_MAIN = 20260422
N_BENCHMARK_DAYS = 450          # ~106,000+ paired measured shoppers at rho=0.85
RHO_BENCHMARK = 0.85
SWEEP_POINTS = 125              # >= 120 points required for Remotion splines
CDF_POINTS = 150                # 0..300s in 2s steps
TIMELINE_POINTS = 180           # 60-minute wave sampled every 20s


def _round_dict(d: Dict[str, Any], ndigits: int = 2) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, float):
            out[k] = round(v, ndigits)
        elif isinstance(v, dict):
            out[k] = _round_dict(v, ndigits)
        else:
            out[k] = v
    return out


def run_main_benchmark() -> Dict[str, Any]:
    """Step 1: 450 paired rush-hour days (~106,000+ measured shoppers) at rho=0.85."""
    print(f"[1/6] Running 6-lane rush-hour benchmark ({N_BENCHMARK_DAYS} paired days, rho={RHO_BENCHMARK})...", flush=True)
    rng = np.random.default_rng(SEED_MAIN)
    rate6 = 6.0 * RHO_BENCHMARK / MEAN_HUMAN_SERVICE_SEC

    policies = [
        "multi_shortest_people",
        "multi_fewest_items",
        "multi_jockeying",
        "serpentine_single",
        "express_lane_10",
        "sco_9kiosk_zero_int",
        "sco_9kiosk_18pct",
        "hybrid_4cash_6sco",
    ]
    buckets: Dict[str, List[ShopperOutcome]] = {p: [] for p in policies}

    sco18_diags = []
    hybrid_diags = []
    all_measured_shoppers: List[Shopper] = []

    for d in range(N_BENCHMARK_DAYS):
        sh = generate_day_shoppers(rng, rate6, warmup_sec=900.0, measure_sec=3600.0)
        all_measured_shoppers.extend(s for s in sh if s.is_measured)

        buckets["multi_shortest_people"].extend(simulate_independent_lanes(sh, 6, "shortest_people")[0])
        buckets["multi_fewest_items"].extend(simulate_independent_lanes(sh, 6, "fewest_items")[0])
        buckets["multi_jockeying"].extend(simulate_jockeying(sh, 6)[0])
        buckets["serpentine_single"].extend(simulate_serpentine(sh, 6)[0])
        buckets["express_lane_10"].extend(simulate_independent_lanes(sh, 6, "express_10")[0])

        o_sco0, _, _ = simulate_sco_bank(sh, n_kiosks=9, n_attendants=1, p_intervention=0.0)
        buckets["sco_9kiosk_zero_int"].extend(o_sco0)

        o_sco18, d_sco18, _ = simulate_sco_bank(sh, n_kiosks=9, n_attendants=1, p_intervention=SCO_INTERVENTION_RATE_DEFAULT)
        buckets["sco_9kiosk_18pct"].extend(o_sco18)
        sco18_diags.append(d_sco18)

        o_hyb, d_hyb, _ = simulate_hybrid_store(sh, n_human=4, n_kiosks=6, n_attendants=1, p_intervention=SCO_INTERVENTION_RATE_DEFAULT, sco_item_cap=20)
        buckets["hybrid_4cash_6sco"].extend(o_hyb)
        hybrid_diags.append(d_hyb)

    summaries: Dict[str, Any] = {}
    for p in policies:
        summaries[p] = _round_dict(summarize_outcomes(buckets[p]), 2)

    # Jockeying extra breakdown
    jockey_m = [o for o in buckets["multi_jockeying"] if o.is_measured]
    j_movers = [o.wait_time for o in jockey_m if o.jockeyed]
    j_stayers = [o.wait_time for o in jockey_m if not o.jockeyed]
    summaries["multi_jockeying"]["jockey_rate_pct"] = round(100.0 * len(j_movers) / len(jockey_m), 2)
    summaries["multi_jockeying"]["jockey_movers_mean_wait_sec"] = round(float(np.mean(j_movers)), 2) if j_movers else 0.0
    summaries["multi_jockeying"]["jockey_stayers_mean_wait_sec"] = round(float(np.mean(j_stayers)), 2) if j_stayers else 0.0

    # SCO diagnostics aggregated over 450 days
    summaries["sco_9kiosk_18pct"]["attendant_utilization_pct"] = round(100.0 * float(np.mean([d.attendant_utilization for d in sco18_diags])), 2)
    summaries["sco_9kiosk_18pct"]["mean_locked_kiosks"] = round(float(np.mean([d.mean_locked_kiosks for d in sco18_diags])), 3)
    summaries["sco_9kiosk_18pct"]["max_simultaneous_locked"] = int(max(d.max_simultaneous_locked for d in sco18_diags))
    summaries["sco_9kiosk_18pct"]["pct_time_2plus_locked"] = round(float(np.mean([d.pct_time_2plus_locked for d in sco18_diags])), 2)
    summaries["sco_9kiosk_18pct"]["pct_time_3plus_locked"] = round(float(np.mean([d.pct_time_3plus_locked for d in sco18_diags])), 2)
    summaries["sco_9kiosk_18pct"]["mean_attendant_wait_sec"] = round(float(np.mean([d.mean_attendant_wait_sec for d in sco18_diags])), 2)

    summaries["hybrid_4cash_6sco"]["attendant_utilization_pct"] = round(100.0 * float(np.mean([d.attendant_utilization for d in hybrid_diags])), 2)
    summaries["hybrid_4cash_6sco"]["mean_locked_kiosks"] = round(float(np.mean([d.mean_locked_kiosks for d in hybrid_diags])), 3)
    summaries["hybrid_4cash_6sco"]["pct_time_2plus_locked"] = round(float(np.mean([d.pct_time_2plus_locked for d in hybrid_diags])), 2)

    # Basket distribution & Inspection Paradox
    items_arr = np.array([s.items for s in all_measured_shoppers], dtype=float)
    serv_arr = np.array([s.human_service_time for s in all_measured_shoppers], dtype=float)
    unweighted_mean = float(np.mean(items_arr))
    duration_weighted_mean = float(np.sum(items_arr * serv_arr) / np.sum(serv_arr))
    mega_mask = items_arr >= 35
    mega_shopper_pct = float(100.0 * np.mean(mega_mask))
    mega_time_pct = float(100.0 * np.sum(serv_arr[mega_mask]) / np.sum(serv_arr))

    mp_m = [o for o in buckets["multi_shortest_people"] if o.is_measured]
    in_serv_ahead = [o.in_service_items_ahead for o in mp_m if o.in_service_items_ahead is not None]
    observed_in_service_mean = float(np.mean(in_serv_ahead))

    # Histogram of basket sizes (1..85)
    hist_counts, _ = np.histogram(items_arr, bins=np.arange(1, 87))
    basket_hist = [
        {"items": int(i + 1), "pct": round(100.0 * float(hist_counts[i]) / len(items_arr), 3)}
        for i in range(len(hist_counts))
    ]

    basket_distribution = {
        "n_measured_shoppers": int(len(items_arr)),
        "unweighted_mean_items": round(unweighted_mean, 2),
        "median_items": round(float(np.median(items_arr)), 1),
        "std_items": round(float(np.std(items_arr)), 2),
        "pct_small_le10": round(100.0 * float(np.mean(items_arr <= 10)), 2),
        "pct_mega_ge35": round(mega_shopper_pct, 2),
        "mega_cart_cashier_time_pct": round(mega_time_pct, 2),
        "duration_weighted_mean_items": round(duration_weighted_mean, 2),
        "inspection_paradox_ratio": round(duration_weighted_mean / unweighted_mean, 3),
        "observed_in_service_mean_items": round(observed_in_service_mean, 2),
        "mean_human_service_sec": round(float(np.mean(serv_arr)), 2),
        "human_service_cv2": round(float(np.var(serv_arr) / (np.mean(serv_arr) ** 2)), 3),
        "histogram": basket_hist,
    }

    # Neighbor-Lane Illusion (exact counterfactuals on multi_shortest_people)
    waited = [o for o in mp_m if o.had_neighbor]
    tied = [o for o in mp_m if o.neighbor_tied_headcount]
    tied_interior = [o for o in tied if 0 < o.lane_id < 5]
    tied_edge = [o for o in tied if o.lane_id in (0, 5)]

    neighbor_illusion = {
        "n_waited_shoppers": int(len(waited)),
        "prob_adjacent_faster_when_waited_pct": round(100.0 * float(np.mean([o.neighbor_was_faster for o in waited])), 2),
        "prob_adjacent_faster_when_tied_pct": round(100.0 * float(np.mean([o.neighbor_tied_was_faster for o in tied])), 2),
        "prob_adjacent_faster_interior_tied_pct": round(100.0 * float(np.mean([o.neighbor_tied_was_faster for o in tied_interior])), 2),
        "prob_adjacent_faster_edge_tied_pct": round(100.0 * float(np.mean([o.neighbor_tied_was_faster for o in tied_edge])), 2),
        "analytical_interior_tied_pct": 66.67,
        "analytical_edge_tied_pct": 50.0,
        "prob_any_other_lane_faster_pct": round(100.0 * float(np.mean([o.any_other_lane_faster for o in waited])), 2),
    }

    # Wait-time CDF (150 points: 0s -> 300s)
    cdf_grid = np.linspace(0.0, 298.0, CDF_POINTS)
    cdf_policies = [
        "multi_shortest_people",
        "multi_fewest_items",
        "multi_jockeying",
        "serpentine_single",
        "express_lane_10",
        "sco_9kiosk_18pct",
    ]
    wait_arrays: Dict[str, np.ndarray] = {}
    for p in cdf_policies:
        wait_arrays[p] = np.array([o.wait_time for o in buckets[p] if o.is_measured], dtype=float)
    exp_small_w = np.array([o.wait_time for o in buckets["express_lane_10"] if o.is_measured and o.items <= 10], dtype=float)
    exp_reg_w = np.array([o.wait_time for o in buckets["express_lane_10"] if o.is_measured and o.items > 10], dtype=float)

    wait_time_cdf: List[Dict[str, float]] = []
    for t_sec in cdf_grid:
        row: Dict[str, float] = {"wait_sec": round(float(t_sec), 1)}
        for p in cdf_policies:
            row[p] = round(100.0 * float(np.mean(wait_arrays[p] <= t_sec)), 2)
        row["express_small_le10"] = round(100.0 * float(np.mean(exp_small_w <= t_sec)), 2)
        row["express_regular_gt10"] = round(100.0 * float(np.mean(exp_reg_w <= t_sec)), 2)
        wait_time_cdf.append(row)

    print(
        f"    -> Measured {len(items_arr):,} paired shoppers. "
        f"Multi={summaries['multi_shortest_people']['mean_wait_sec']}s, "
        f"Items={summaries['multi_fewest_items']['mean_wait_sec']}s, "
        f"Serp={summaries['serpentine_single']['mean_wait_sec']}s, "
        f"Exp10={summaries['express_lane_10']['mean_wait_sec']}s, "
        f"SCO9(18%)={summaries['sco_9kiosk_18pct']['mean_wait_sec']}s",
        flush=True,
    )

    return {
        "benchmark_6lane_rush_hour": summaries,
        "basket_distribution": basket_distribution,
        "neighbor_lane_illusion": neighbor_illusion,
        "wait_time_cdf": wait_time_cdf,
    }


def run_equal_labor_5staff() -> Dict[str, Any]:
    """Step 2: Fair Equal-Labor 5-Staff comparison at 5-cashier rush hour (rho_5 = 0.85)."""
    print("[2/6] Running Equal-Labor 5-Staff comparison (300 paired days, rho_5=0.85)...", flush=True)
    rng = np.random.default_rng(SEED_MAIN + 1)
    rate5 = 5.0 * 0.85 / MEAN_HUMAN_SERVICE_SEC

    b_c5m: List[ShopperOutcome] = []
    b_c5s: List[ShopperOutcome] = []
    b_hyb18: List[ShopperOutcome] = []
    b_hyb0: List[ShopperOutcome] = []

    for _ in range(300):
        sh = generate_day_shoppers(rng, rate5, warmup_sec=900.0, measure_sec=3600.0)
        b_c5m.extend(simulate_independent_lanes(sh, 5, "shortest_people")[0])
        b_c5s.extend(simulate_serpentine(sh, 5)[0])
        b_hyb18.extend(simulate_hybrid_store(sh, 4, 6, 1, p_intervention=SCO_INTERVENTION_RATE_DEFAULT, sco_item_cap=20)[0])
        b_hyb0.extend(simulate_hybrid_store(sh, 4, 6, 1, p_intervention=0.0, sco_item_cap=20)[0])

    res = {
        "arrival_rate_per_min": round(rate5 * 60.0, 2),
        "target_rho_5cashiers": 0.85,
        "cashiers_5_multi": _round_dict(summarize_outcomes(b_c5m), 2),
        "cashiers_5_serpentine": _round_dict(summarize_outcomes(b_c5s), 2),
        "hybrid_4cash_6sco_18pct": _round_dict(summarize_outcomes(b_hyb18), 2),
        "hybrid_4cash_6sco_0pct": _round_dict(summarize_outcomes(b_hyb0), 2),
    }
    print(
        f"    -> 5-Staff: 5CashMulti={res['cashiers_5_multi']['mean_wait_sec']}s (tot {res['cashiers_5_multi']['mean_total_sec']}s), "
        f"5CashSerp={res['cashiers_5_serpentine']['mean_wait_sec']}s, "
        f"Hybrid(4C+6SCO)={res['hybrid_4cash_6sco_18pct']['mean_wait_sec']}s (tot {res['hybrid_4cash_6sco_18pct']['mean_total_sec']}s)",
        flush=True,
    )
    return res


def run_utilization_sweeps() -> Dict[str, Any]:
    """Step 3: 125-point CRN utilization sweeps (Full 6-Lane Store + 6-SCO Pod vs 2/3 Cashiers)."""
    print(f"[3/6] Running {SWEEP_POINTS}-point CRN utilization sweeps...", flush=True)
    rng = np.random.default_rng(SEED_MAIN + 2)
    # 10,000 shoppers per CRN stream (8,000 measured) gives very low variance and smooth curves
    unit_arr, template = generate_crn_base_stream(rng, n_shoppers=10_000)

    # 3A. Full 6-lane store sweep: rho in [0.25, 0.92]
    rhos = np.linspace(0.25, 0.92, SWEEP_POINTS)
    store_sweep: List[Dict[str, float]] = []

    for rho in rhos:
        rate6 = 6.0 * float(rho) / MEAN_HUMAN_SERVICE_SEC
        sh = instantiate_crn_stream(unit_arr, template, rate6, warmup_frac=0.20)
        warmup_t = sh[int(len(sh) * 0.20)].arrival_time
        measure_dur = sh[-1].arrival_time - warmup_t

        s_mp = summarize_outcomes(simulate_independent_lanes(sh, 6, "shortest_people")[0])
        s_mi = summarize_outcomes(simulate_independent_lanes(sh, 6, "fewest_items")[0])
        s_sp = summarize_outcomes(simulate_serpentine(sh, 6)[0])
        s_ex = summarize_outcomes(simulate_independent_lanes(sh, 6, "express_10")[0])

        o_sco0, _, _ = simulate_sco_bank(sh, 9, 1, 0.0, warmup_sec=warmup_t, measure_sec=measure_dur)
        o_sco18, d_sco18, _ = simulate_sco_bank(sh, 9, 1, SCO_INTERVENTION_RATE_DEFAULT, warmup_sec=warmup_t, measure_sec=measure_dur)
        s_sco0 = summarize_outcomes(o_sco0)
        s_sco18 = summarize_outcomes(o_sco18)

        store_sweep.append({
            "rho": round(float(rho), 4),
            "arrival_rate_per_min": round(rate6 * 60.0, 3),
            "multi_people_wait_sec": round(s_mp["mean_wait_sec"], 2),
            "multi_people_p95_sec": round(s_mp["p95_wait_sec"], 2),
            "multi_items_wait_sec": round(s_mi["mean_wait_sec"], 2),
            "serpentine_wait_sec": round(s_sp["mean_wait_sec"], 2),
            "serpentine_p95_sec": round(s_sp["p95_wait_sec"], 2),
            "serpentine_total_sec": round(s_sp["mean_total_sec"], 2),
            "express10_wait_sec": round(s_ex["mean_wait_sec"], 2),
            "express10_regular_wait_sec": round(s_ex["regular_basket_mean_wait_sec"], 2),
            "sco9_zero_int_wait_sec": round(s_sco0["mean_wait_sec"], 2),
            "sco9_zero_int_total_sec": round(s_sco0["mean_total_sec"], 2),
            "sco9_18pct_wait_sec": round(s_sco18["mean_wait_sec"], 2),
            "sco9_18pct_p95_sec": round(s_sco18["p95_wait_sec"], 2),
            "sco9_18pct_total_sec": round(s_sco18["mean_total_sec"], 2),
            "sco9_attendant_util_pct": round(100.0 * d_sco18.attendant_utilization, 2),
            "sco9_mean_locked_kiosks": round(d_sco18.mean_locked_kiosks, 3),
        })

    # 3B. Pod comparison: 6 SCO kiosks + 1 attendant vs 2 human cashiers vs 3 human cashiers
    # Traffic sweep from 0.50 to 2.65 shoppers/min (125 points)
    pod_rates_pm = np.linspace(0.50, 2.65, SWEEP_POINTS)
    pod_sweep: List[Dict[str, float]] = []
    for rpm in pod_rates_pm:
        rps = float(rpm) / 60.0
        sh = instantiate_crn_stream(unit_arr, template, rps, warmup_frac=0.20)
        warmup_t = sh[int(len(sh) * 0.20)].arrival_time
        measure_dur = sh[-1].arrival_time - warmup_t

        s_2c = summarize_outcomes(simulate_serpentine(sh, 2)[0])
        s_3c = summarize_outcomes(simulate_serpentine(sh, 3)[0])
        o_6s0, _, _ = simulate_sco_bank(sh, 6, 1, 0.0, warmup_sec=warmup_t, measure_sec=measure_dur)
        o_6s18, d_6s18, _ = simulate_sco_bank(sh, 6, 1, SCO_INTERVENTION_RATE_DEFAULT, warmup_sec=warmup_t, measure_sec=measure_dur)
        s_6s0 = summarize_outcomes(o_6s0)
        s_6s18 = summarize_outcomes(o_6s18)

        pod_sweep.append({
            "arrival_rate_per_min": round(float(rpm), 3),
            "cashiers_2_wait_sec": round(s_2c["mean_wait_sec"], 2),
            "cashiers_2_total_sec": round(s_2c["mean_total_sec"], 2),
            "cashiers_3_wait_sec": round(s_3c["mean_wait_sec"], 2),
            "cashiers_3_total_sec": round(s_3c["mean_total_sec"], 2),
            "sco6_zero_int_wait_sec": round(s_6s0["mean_wait_sec"], 2),
            "sco6_zero_int_total_sec": round(s_6s0["mean_total_sec"], 2),
            "sco6_18pct_wait_sec": round(s_6s18["mean_wait_sec"], 2),
            "sco6_18pct_p95_sec": round(s_6s18["p95_wait_sec"], 2),
            "sco6_18pct_total_sec": round(s_6s18["mean_total_sec"], 2),
            "sco6_attendant_util_pct": round(100.0 * d_6s18.attendant_utilization, 2),
            "sco6_mean_locked_kiosks": round(d_6s18.mean_locked_kiosks, 3),
        })

    print(
        f"    -> Store sweep rho=0.25..0.92 done. At rho=0.92: Serp={store_sweep[-1]['serpentine_wait_sec']}s vs SCO9(18%)={store_sweep[-1]['sco9_18pct_wait_sec']}s",
        flush=True,
    )
    return {
        "utilization_sweep": store_sweep,
        "pod_utilization_sweep": pod_sweep,
    }


def run_intervention_sweep() -> List[Dict[str, float]]:
    """Step 4: 125-point CRN intervention-rate sweep (0% -> 30%) at rush hour."""
    print(f"[4/6] Running {SWEEP_POINTS}-point CRN intervention-rate sweep (0% -> 30%)...", flush=True)
    rng = np.random.default_rng(SEED_MAIN + 3)
    unit_arr, template = generate_crn_base_stream(rng, n_shoppers=12_000)

    rate6 = 6.0 * RHO_BENCHMARK / MEAN_HUMAN_SERVICE_SEC
    sh6 = instantiate_crn_stream(unit_arr, template, rate6, warmup_frac=0.20)
    w6 = sh6[int(len(sh6) * 0.20)].arrival_time
    m6 = sh6[-1].arrival_time - w6

    rate_pod = 2.45 / 60.0
    sh_pod = instantiate_crn_stream(unit_arr, template, rate_pod, warmup_frac=0.20)
    wp = sh_pod[int(len(sh_pod) * 0.20)].arrival_time
    mp = sh_pod[-1].arrival_time - wp

    # Human reference on same sh6 stream
    s_serp_ref = summarize_outcomes(simulate_serpentine(sh6, 6)[0])
    s_multi_ref = summarize_outcomes(simulate_independent_lanes(sh6, 6, "shortest_people")[0])

    p_grid = np.linspace(0.0, 0.30, SWEEP_POINTS)
    sweep: List[Dict[str, float]] = []

    for p_int in p_grid:
        o9, d9, _ = simulate_sco_bank(sh6, 9, 1, float(p_int), warmup_sec=w6, measure_sec=m6)
        s9 = summarize_outcomes(o9)

        o6, d6, _ = simulate_sco_bank(sh_pod, 6, 1, float(p_int), warmup_sec=wp, measure_sec=mp)
        s6 = summarize_outcomes(o6)

        sweep.append({
            "intervention_rate_pct": round(100.0 * float(p_int), 2),
            "sco9_mean_wait_sec": round(s9["mean_wait_sec"], 2),
            "sco9_p95_wait_sec": round(s9["p95_wait_sec"], 2),
            "sco9_mean_total_sec": round(s9["mean_total_sec"], 2),
            "sco9_attendant_util_pct": round(100.0 * d9.attendant_utilization, 2),
            "sco9_mean_locked_kiosks": round(d9.mean_locked_kiosks, 3),
            "sco9_pct_time_2plus_locked": round(d9.pct_time_2plus_locked, 2),
            "sco9_pct_time_3plus_locked": round(d9.pct_time_3plus_locked, 2),
            "sco6_mean_wait_sec": round(s6["mean_wait_sec"], 2),
            "sco6_p95_wait_sec": round(s6["p95_wait_sec"], 2),
            "sco6_mean_total_sec": round(s6["mean_total_sec"], 2),
            "sco6_attendant_util_pct": round(100.0 * d6.attendant_utilization, 2),
            "ref_6cash_serpentine_wait_sec": round(s_serp_ref["mean_wait_sec"], 2),
            "ref_6cash_multi_wait_sec": round(s_multi_ref["mean_wait_sec"], 2),
        })

    print(
        f"    -> Intervention 0% -> 18% -> 30%: "
        f"SCO9 wait {sweep[0]['sco9_mean_wait_sec']}s -> {sweep[75]['sco9_mean_wait_sec']}s -> {sweep[-1]['sco9_mean_wait_sec']}s",
        flush=True,
    )
    return sweep


def run_rush_hour_timeline() -> List[Dict[str, float]]:
    """Step 5: 180-point (60-min) rush-hour wave queue-length timeline averaged over 100 days."""
    print(f"[5/6] Running {TIMELINE_POINTS}-point 60-minute rush-hour wave timeline (100 paired days)...", flush=True)
    rng = np.random.default_rng(SEED_MAIN + 4)
    base_rate = 6.0 / MEAN_HUMAN_SERVICE_SEC  # rho=1.0 reference rate
    warmup_sec = 900.0
    measure_sec = 3600.0

    # Smooth cosine bell wave: rho starts at 0.60, peaks at 0.94 at minute 30, eases to 0.60 at minute 60
    def wave_mult(t: float) -> float:
        if t < warmup_sec:
            return 0.60
        u = (t - warmup_sec) / measure_sec  # 0..1
        return 0.60 + 0.34 * 0.5 * (1.0 - math.cos(2.0 * math.pi * u))

    sample_times = warmup_sec + np.linspace(0.0, measure_sec, TIMELINE_POINTS)
    n_wave_days = 100

    acc = {
        "multi_shortest_people": np.zeros(TIMELINE_POINTS, dtype=float),
        "serpentine_single": np.zeros(TIMELINE_POINTS, dtype=float),
        "express_lane_10": np.zeros(TIMELINE_POINTS, dtype=float),
        "sco_9kiosk_zero_int": np.zeros(TIMELINE_POINTS, dtype=float),
        "sco_9kiosk_18pct": np.zeros(TIMELINE_POINTS, dtype=float),
    }

    for _ in range(n_wave_days):
        sh = generate_day_shoppers(rng, base_rate, warmup_sec=warmup_sec, measure_sec=measure_sec, rate_multiplier_fn=wave_mult)
        acc["multi_shortest_people"] += simulate_independent_lanes(sh, 6, "shortest_people", sample_times=sample_times)[1]
        acc["serpentine_single"] += simulate_serpentine(sh, 6, sample_times=sample_times)[1]
        acc["express_lane_10"] += simulate_independent_lanes(sh, 6, "express_10", sample_times=sample_times)[1]
        acc["sco_9kiosk_zero_int"] += simulate_sco_bank(sh, 9, 1, 0.0, warmup_sec=warmup_sec, measure_sec=measure_sec, sample_times=sample_times)[2]
        acc["sco_9kiosk_18pct"] += simulate_sco_bank(sh, 9, 1, SCO_INTERVENTION_RATE_DEFAULT, warmup_sec=warmup_sec, measure_sec=measure_sec, sample_times=sample_times)[2]

    timeline: List[Dict[str, float]] = []
    for idx in range(TIMELINE_POINTS):
        minute = float((sample_times[idx] - warmup_sec) / 60.0)
        timeline.append({
            "minute": round(minute, 2),
            "rho_demand": round(wave_mult(float(sample_times[idx])), 3),
            "multi_shortest_people_queue": round(float(acc["multi_shortest_people"][idx] / n_wave_days), 2),
            "serpentine_single_queue": round(float(acc["serpentine_single"][idx] / n_wave_days), 2),
            "express_lane_10_queue": round(float(acc["express_lane_10"][idx] / n_wave_days), 2),
            "sco_9kiosk_zero_int_queue": round(float(acc["sco_9kiosk_zero_int"][idx] / n_wave_days), 2),
            "sco_9kiosk_18pct_queue": round(float(acc["sco_9kiosk_18pct"][idx] / n_wave_days), 2),
        })

    peak_idx = int(np.argmax(acc["sco_9kiosk_18pct"]))
    print(
        f"    -> Peak wave at min {timeline[peak_idx]['minute']}: "
        f"Serp={timeline[peak_idx]['serpentine_single_queue']} waiting vs "
        f"Multi={timeline[peak_idx]['multi_shortest_people_queue']} vs "
        f"SCO9(18%)={timeline[peak_idx]['sco_9kiosk_18pct_queue']}",
        flush=True,
    )
    return timeline


def extract_clean_micro_example() -> Dict[str, Any]:
    """Step 6: Extract 1 exact, clean rush-hour shopper (~8 items) with dramatic,
    representative divergence across multi_shortest_people, multi_fewest_items,
    serpentine_single, and sco_9kiosk_18pct (during an attendant lockup).
    """
    print("[6/6] Extracting clean micro-example shopper trace...", flush=True)
    rng = np.random.default_rng(SEED_MAIN + 5)
    rate6 = 6.0 * RHO_BENCHMARK / MEAN_HUMAN_SERVICE_SEC

    best_candidate = None
    best_score = -1e9

    for day_idx in range(150):
        sh = generate_day_shoppers(rng, rate6, warmup_sec=900.0, measure_sec=3600.0)
        o_mp, _ = simulate_independent_lanes(sh, 6, "shortest_people")
        o_mi, _ = simulate_independent_lanes(sh, 6, "fewest_items")
        o_sp, _ = simulate_serpentine(sh, 6)
        o_sco, _, _ = simulate_sco_bank(sh, 9, 1, SCO_INTERVENTION_RATE_DEFAULT)

        for i, s in enumerate(sh):
            if not s.is_measured:
                continue
            if s.items != 8:
                continue
            mp, mi, sp, sco = o_mp[i], o_mi[i], o_sp[i], o_sco[i]
            # Look for a clean Primer-style illustrative shopper:
            # - 8 items (~50s human checkout, ~65s SCO scan)
            # - In multi_shortest_people: stuck behind a mega-cart (>=35 items), neighbor faster, wait 80-190s
            # - In multi_fewest_items: dodges the mega-cart, much shorter wait (<55s)
            # - In serpentine_single: clean short wait (<50s)
            # - In sco_9kiosk_18pct: hits an intervention + attendant lockup (total >= 150s)
            if (
                mp.in_service_items_ahead is not None
                and mp.in_service_items_ahead >= 35
                and mp.neighbor_was_faster
                and 80.0 <= mp.wait_time <= 190.0
                and mi.wait_time <= 55.0
                and sp.wait_time <= 50.0
                and sco.intervention_triggered
                and sco.attendant_wait >= 5.0
                and sco.total_time >= 150.0
            ):
                score = (mp.wait_time - sp.wait_time) + sco.attendant_wait * 2.0
                if score > best_score:
                    best_score = score
                    best_candidate = (day_idx, s, mp, mi, sp, sco)

    assert best_candidate is not None, "Failed to find clean micro-example shopper!"
    day_idx, s, mp, mi, sp, sco = best_candidate
    arr_min = (s.arrival_time - 900.0) / 60.0

    micro = {
        "day_index": int(day_idx),
        "shopper_id": int(s.shopper_id),
        "arrival_minute_in_rush_hour": round(arr_min, 2),
        "items": int(s.items),
        "human_service_sec": round(s.human_service_time, 1),
        "sco_base_service_sec": round(s.sco_base_service_time, 1),
        "multi_shortest_people": {
            "lane_id": int(mp.lane_id),
            "in_service_items_ahead": int(mp.in_service_items_ahead),
            "neighbor_was_faster": bool(mp.neighbor_was_faster),
            "wait_sec": round(mp.wait_time, 1),
            "service_sec": round(mp.service_time, 1),
            "total_sec": round(mp.total_time, 1),
        },
        "multi_fewest_items": {
            "lane_id": int(mi.lane_id),
            "wait_sec": round(mi.wait_time, 1),
            "service_sec": round(mi.service_time, 1),
            "total_sec": round(mi.total_time, 1),
        },
        "serpentine_single": {
            "lane_id": int(sp.lane_id),
            "wait_sec": round(sp.wait_time, 1),
            "service_sec": round(sp.service_time, 1),
            "total_sec": round(sp.total_time, 1),
        },
        "sco_9kiosk_18pct": {
            "kiosk_id": int(sco.lane_id),
            "intervention_triggered": bool(sco.intervention_triggered),
            "attendant_wait_sec": round(sco.attendant_wait, 1),
            "resolution_sec": round(s.intervention_duration, 1),
            "wait_sec": round(sco.wait_time, 1),
            "service_sec": round(sco.service_time, 1),
            "total_sec": round(sco.total_time, 1),
        },
    }
    print(
        f"    -> Clean 8-item shopper (day {day_idx}, min {micro['arrival_minute_in_rush_hour']}): "
        f"Multi={micro['multi_shortest_people']['total_sec']}s (wait {micro['multi_shortest_people']['wait_sec']}s behind {micro['multi_shortest_people']['in_service_items_ahead']}-item cart) | "
        f"Items={micro['multi_fewest_items']['total_sec']}s | "
        f"Serp={micro['serpentine_single']['total_sec']}s | "
        f"SCO={micro['sco_9kiosk_18pct']['total_sec']}s (att wait {micro['sco_9kiosk_18pct']['attendant_wait_sec']}s)",
        flush=True,
    )
    return micro


def main() -> None:
    t0 = time.perf_counter()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    main_res = run_main_benchmark()
    eq5_res = run_equal_labor_5staff()
    sweeps_res = run_utilization_sweeps()
    int_sweep = run_intervention_sweep()
    timeline = run_rush_hour_timeline()
    micro = extract_clean_micro_example()

    payload = {
        "metadata": {
            "episode": "ep22-checkout-lines",
            "seed": SEED_MAIN,
            "n_benchmark_days": N_BENCHMARK_DAYS,
            "benchmark_rho": RHO_BENCHMARK,
            "n_measured_shoppers": main_res["basket_distribution"]["n_measured_shoppers"],
            "parameters": {
                "n_lanes": 6,
                "human_items_per_min": round(60.0 / HUMAN_SEC_PER_ITEM, 1),
                "human_sec_per_item": HUMAN_SEC_PER_ITEM,
                "human_overhead_mean_sec": HUMAN_OVERHEAD_MEAN,
                "sco_items_per_min": round(60.0 / SCO_SEC_PER_ITEM, 1),
                "sco_sec_per_item": SCO_SEC_PER_ITEM,
                "sco_overhead_mean_sec": SCO_OVERHEAD_MEAN,
                "sco_intervention_rate_baseline": SCO_INTERVENTION_RATE_DEFAULT,
                "sco_resolution_mean_sec": SCO_RESOLUTION_MEAN,
                "quick_trip_prob": QUICK_TRIP_PROB,
                "theoretical_mean_human_service_sec": round(MEAN_HUMAN_SERVICE_SEC, 2),
            },
            "curve_lengths": {
                "utilization_sweep": len(sweeps_res["utilization_sweep"]),
                "pod_utilization_sweep": len(sweeps_res["pod_utilization_sweep"]),
                "intervention_sweep": len(int_sweep),
                "wait_time_cdf": len(main_res["wait_time_cdf"]),
                "rush_hour_timeline": len(timeline),
            },
        },
        "basket_distribution": main_res["basket_distribution"],
        "benchmark_6lane_rush_hour": main_res["benchmark_6lane_rush_hour"],
        "equal_labor_5staff": eq5_res,
        "neighbor_lane_illusion": main_res["neighbor_lane_illusion"],
        "utilization_sweep": sweeps_res["utilization_sweep"],
        "pod_utilization_sweep": sweeps_res["pod_utilization_sweep"],
        "intervention_sweep": int_sweep,
        "wait_time_cdf": main_res["wait_time_cdf"],
        "rush_hour_timeline": timeline,
        "micro_example": micro,
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    elapsed = time.perf_counter() - t0
    print(f"Done! Saved {RESULTS_PATH} in {elapsed:.1f}s.", flush=True)


if __name__ == "__main__":
    main()

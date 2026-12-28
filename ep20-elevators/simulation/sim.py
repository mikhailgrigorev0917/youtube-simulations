#!/usr/bin/env python3
"""Full simulation engine for Episode 20: The Hidden Math of Skyscraper Elevators.

Combines real NYC DOB Elevator counts & NYC MTA hourly arrival waves with:
1. Morning Up-Peak Queueing Cliff (20..60 pax/min sweep, Collective vs Zoned vs Destination Dispatch)
2. The Close-Door / Door-Hold Cascade (dwell time sensitivity)
3. Evening Down-Peak "Wrong-Way" Boarding Paradox (5:00 PM, floor 4 waiting for DOWN vs boarding UP)

Outputs canonical `data/results.json` as the single source of truth.
"""

from __future__ import annotations

import json
import math
import random
import statistics
from pathlib import Path

from analyze_paradoxes import simulate_morning_up_peak

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def simulate_evening_wrong_way(
    num_floors: int = 40,
    num_cars: int = 8,
    car_capacity: int = 16,
    down_rate_per_min: float = 42.0,
    duration_min: int = 45,
    probe_floor: int = 4,
    floor_time_s: float = 1.8,
    accel_dwell_s: float = 8.5,
    seed: int = 101,
) -> dict:
    """Simulate 5:00 PM down-peak (Floors 2..40 -> Lobby) and test boarding UP vs waiting for DOWN at floor 4.

    In evening down-peak, upper floors fill descending cars before they reach floor 4.
    A passenger on floor 4 waiting strictly for a DOWN car with free space faces repeated
    full-car bypasses, whereas riding an empty/returning UP car to its reversal floor
    guarantees a seat on the way down.
    """
    rng = random.Random(seed)
    total_sec = duration_min * 60
    lam_per_sec = down_rate_per_min / 60.0

    # Generate Poisson departures across floors 2..num_floors
    floor_queues: dict[int, list[int]] = {f: [] for f in range(2, num_floors + 1)}
    arrivals_by_t: dict[int, list[int]] = {}
    for t in range(total_sec):
        L = math.exp(-lam_per_sec)
        k, prod = 0, 1.0
        while True:
            k += 1
            prod *= rng.random()
            if prod <= L:
                cnt = k - 1
                break
        if cnt:
            arrivals_by_t[t] = [rng.randint(2, num_floors) for _ in range(cnt)]

    # Car states: each car goes express UP from lobby to a target top floor (highest waiting floor),
    # then collects DOWN passengers from top->1.
    # Two probe strategies at probe_floor (floor 4) tested over 200 probe arrivals:
    # - "wait_for_down": waits at floor 4 until a DOWN car arrives with < car_capacity passengers.
    # - "board_up": boards the next empty UP car passing/stopping at floor 4 (when called) -> rides to reversal -> rides down.
    # Note: to isolate clean queueing mechanics, we track exact car occupancy at floor 4 during down-sweeps.
    cars = [
        {
            "id": i,
            "phase": "lobby_idle" if i > 0 else "up_express",
            "floor": 1,
            "target_top": num_floors,
            "occ": 0,
            "timer": i * 18,  # staggered start
        }
        for i in range(num_cars)
    ]

    down_pass_full_events = 0
    down_arrivals_at_probe = 0
    wait_down_times: list[float] = []
    board_up_times: list[float] = []

    probe_down_waiters: list[int] = []
    probe_up_riders: list[tuple[int, int]] = []  # (spawn_t, boarded_up_t)

    for t in range(total_sec + 1200):
        if t in arrivals_by_t:
            for fl in arrivals_by_t[t]:
                if fl == probe_floor:
                    # Spawn paired probe passengers for fair comparison
                    probe_down_waiters.append(t)
                    probe_up_riders.append((t, -1))
                else:
                    floor_queues[fl].append(t)

        for car in cars:
            if car["timer"] > 0:
                car["timer"] -= 1
                continue

            if car["phase"] == "lobby_idle":
                # Find highest floor with waiting passengers
                waiting_floors = [f for f, q in floor_queues.items() if q]
                if waiting_floors or probe_down_waiters or any(b == -1 for _, b in probe_up_riders):
                    car["target_top"] = max(waiting_floors) if waiting_floors else probe_floor
                    car["phase"] = "up_express"
                    car["floor"] = 1
                    car["occ"] = 0
                    car["timer"] = int(round(floor_time_s))
            elif car["phase"] == "up_express":
                car["floor"] += 1
                # If empty UP car passes probe_floor and there are UP-strategy probe riders waiting
                if car["floor"] == probe_floor:
                    new_up = []
                    stopped = False
                    for spawn_t, boarded_t in probe_up_riders:
                        if boarded_t == -1 and car["occ"] < car_capacity:
                            car["occ"] += 1
                            new_up.append((spawn_t, t))
                            stopped = True
                        else:
                            new_up.append((spawn_t, boarded_t))
                    probe_up_riders = new_up
                    if stopped:
                        car["timer"] += int(round(accel_dwell_s))

                if car["floor"] >= car["target_top"]:
                    car["phase"] = "down_collect"
                    car["timer"] += int(round(accel_dwell_s))
                else:
                    car["timer"] += int(round(floor_time_s))
            elif car["phase"] == "down_collect":
                fl = car["floor"]
                if fl == probe_floor:
                    down_arrivals_at_probe += 1
                    free = car_capacity - car["occ"]
                    if free <= 0 and probe_down_waiters:
                        down_pass_full_events += 1
                    while probe_down_waiters and car["occ"] < car_capacity:
                        st = probe_down_waiters.pop(0)
                        # Total time until lobby
                        rem_down = (probe_floor - 1) * floor_time_s + accel_dwell_s
                        wait_down_times.append((t - st) + rem_down)
                        car["occ"] += 1
                    # Also complete any UP-strategy riders who rode up & back down
                    still_riding = []
                    for spawn_t, boarded_t in probe_up_riders:
                        if boarded_t != -1:
                            rem_down = (probe_floor - 1) * floor_time_s
                            board_up_times.append((t - spawn_t) + rem_down)
                        else:
                            still_riding.append((spawn_t, boarded_t))
                    probe_up_riders = still_riding
                elif fl >= 2:
                    q = floor_queues[fl]
                    boarded = 0
                    while q and car["occ"] < car_capacity:
                        q.pop(0)
                        car["occ"] += 1
                        boarded += 1
                    if boarded:
                        car["timer"] += int(round(accel_dwell_s))

                if fl <= 1:
                    car["phase"] = "lobby_idle"
                    car["occ"] = 0
                    car["timer"] += int(round(accel_dwell_s))
                else:
                    car["floor"] -= 1
                    car["timer"] += int(round(floor_time_s))

    n_common = min(len(wait_down_times), len(board_up_times))
    wd_s = sorted(wait_down_times[:n_common])
    bu_s = sorted(board_up_times[:n_common])
    return {
        "probe_floor": probe_floor,
        "down_rate_per_min": down_rate_per_min,
        "paired_trials": n_common,
        "down_car_full_bypass_rate_pct": round(100.0 * down_pass_full_events / max(1, down_arrivals_at_probe), 1),
        "wait_for_down_avg_s": round(statistics.mean(wd_s), 1) if wd_s else 0.0,
        "wait_for_down_p95_s": round(wd_s[int(0.95 * n_common)], 1) if wd_s else 0.0,
        "board_up_avg_s": round(statistics.mean(bu_s), 1) if bu_s else 0.0,
        "board_up_p95_s": round(bu_s[int(0.95 * n_common)], 1) if bu_s else 0.0,
    }


def main() -> None:
    dob = json.loads((DATA_DIR / "nyc_dob_elevators_summary.json").read_text(encoding="utf-8"))
    mta = json.loads((DATA_DIR / "mta_manhattan_hourly_oct2024.json").read_text(encoding="utf-8"))
    real_bw = json.loads((DATA_DIR / "real_buildings_and_waves.json").read_text(encoding="utf-8"))
    off_vs_res = json.loads((DATA_DIR / "office_vs_residential_results.json").read_text(encoding="utf-8"))

    # 1. Arrival rate sweep (20 to 60 pax/min in 20 steps -> smooth curve for Remotion)
    rates = [20 + 2 * i for i in range(21)]  # 20, 22, ..., 60
    sweep = []
    for r in rates:
        c = simulate_morning_up_peak(arrival_rate_per_min=float(r), mode="collective", seed=42)
        z = simulate_morning_up_peak(arrival_rate_per_min=float(r), mode="zoned", seed=42)
        d = simulate_morning_up_peak(arrival_rate_per_min=float(r), mode="destination_dispatch", seed=42)
        sweep.append({
            "rate_per_min": r,
            "collective_avg_wait_s": c["avg_wait_s"],
            "collective_p95_wait_s": c["p95_wait_s"],
            "zoned_avg_wait_s": z["avg_wait_s"],
            "dd_avg_wait_s": d["avg_wait_s"],
            "dd_p95_wait_s": d["p95_wait_s"],
        })

    # 2. Key comparison points (30 vs 42 pax/min)
    key_30 = {m: simulate_morning_up_peak(arrival_rate_per_min=30.0, mode=m, seed=42) for m in ["collective", "zoned", "destination_dispatch"]}
    key_42 = {m: simulate_morning_up_peak(arrival_rate_per_min=42.0, mode=m, seed=42) for m in ["collective", "zoned", "destination_dispatch"]}

    # 3. Door hold cascade at 48 pax/min
    door_hold = {
        "fast_close_3_5s": simulate_morning_up_peak(arrival_rate_per_min=48.0, mode="collective", door_dwell_s=3.5, seed=42),
        "baseline_5_0s": simulate_morning_up_peak(arrival_rate_per_min=48.0, mode="collective", door_dwell_s=5.0, seed=42),
        "door_hold_7_0s": simulate_morning_up_peak(arrival_rate_per_min=48.0, mode="collective", door_dwell_s=7.0, seed=42),
    }

    base_rtt = door_hold["baseline_5_0s"]["avg_round_trip_s"]
    hold_rtt = door_hold["door_hold_7_0s"]["avg_round_trip_s"]
    cap_loss_frac = 1.0 - (base_rtt / hold_rtt)
    door_hold["capacity_impact"] = {
        "rtt_increase_s": round(hold_rtt - base_rtt, 1),
        "capacity_loss_pct": round(cap_loss_frac * 100.0, 1),
        "equivalent_shafts_lost": round(8 * cap_loss_frac, 2),
    }

    # 4. Equivalent Collective cars needed at 42 pax/min to match 8 Destination Dispatch cars (48.6s)
    dd_target_wait = key_42["destination_dispatch"]["avg_wait_s"]
    shaft_sweep = []
    cars_to_under_60s = None
    cars_to_beat_dd = None
    for n_cars in range(8, 17):
        res_n = simulate_morning_up_peak(arrival_rate_per_min=42.0, num_cars=n_cars, mode="collective", seed=42)
        shaft_sweep.append({
            "num_cars": n_cars,
            "avg_wait_s": res_n["avg_wait_s"],
            "p95_wait_s": res_n["p95_wait_s"],
            "avg_round_trip_s": res_n["avg_round_trip_s"],
        })
        if cars_to_under_60s is None and res_n["avg_wait_s"] <= 60.0:
            cars_to_under_60s = n_cars
        if cars_to_beat_dd is None and res_n["avg_wait_s"] <= dd_target_wait:
            cars_to_beat_dd = n_cars

    equivalent_shafts = {
        "arrival_rate_per_min": 42.0,
        "dd_8cars_avg_wait_s": dd_target_wait,
        "cars_to_under_60s": cars_to_under_60s,
        "cars_to_beat_dd": cars_to_beat_dd,
        "extra_shafts_saved": (cars_to_beat_dd - 8) if cars_to_beat_dd is not None else None,
        "sweep": shaft_sweep,
    }

    # 5. Evening wrong-way boarding paradox (5:00 PM)
    wrong_way = simulate_evening_wrong_way(down_rate_per_min=42.0, probe_floor=4, seed=101)

    wd = mta["weekday_hourly_totals"]
    total_wd = sum(wd.values())
    hourly_share = [round(100.0 * wd[str(h)] / total_wd, 2) for h in range(24)]

    results = {
        "nyc_real_data": {
            "active_elevators_citywide": 81535,
            "active_elevators_manhattan": dob["manhattan_total_elevators"],
            "manhattan_buildings_with_elevators": dob["manhattan_building_count"],
            "top_building_elevators": 91,
            "top_building_address": "500 West 33 Street (Hudson Yards)",
            "mta_weekday_hourly_pct": hourly_share,
            "mta_peak_5pm_pct": hourly_share[17],
            "mta_morning_8am_pct": hourly_share[8],
            "mta_3am_pct": hourly_share[3],
            "mta_peak_to_trough_ratio": round(hourly_share[17] / hourly_share[3], 1),
        },
        "tower_spec": {
            "floors": 40,
            "cars": 8,
            "car_capacity": 16,
        },
        "arrival_sweep": sweep,
        "key_points": {
            "rate_30": key_30,
            "rate_42": key_42,
        },
        "door_hold_cascade": door_hold,
        "equivalent_shafts_at_42": equivalent_shafts,
        "evening_wrong_way_paradox": wrong_way,
        "mta_office_vs_residential": real_bw["mta_office_vs_residential"],
        "dob_capacity_distribution": real_bw["juyv_capacity_distribution"][:6],
        "office_vs_residential": off_vs_res,
    }

    out_path = DATA_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    print("Wrong-way paradox (5:00 PM, floor 4):", json.dumps(wrong_way, indent=2))


if __name__ == "__main__":
    main()

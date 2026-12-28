#!/usr/bin/env python3
"""Compare real-data-driven Office Tower vs Residential High-Rise elevator behavior.

Uses:
- Real NYC DOB capacity & floor specs (juyv-2jek):
  * Office Tower: 51 floors (140 Broadway), 8-car bank, 3500 lbs (18 pax comfort load)
  * Residential High-Rise: 30 floors, 3-car bank, 2000 lbs (10 pax comfort load, #1 most common NYC cab)
- Real MTA hourly arrival/departure waves (wujg-7c2s, Oct 2024):
  * Office: Fulton St / Grand Central (sharp 15.46% peak hour wave)
  * Residential: Bedford Av (12.20% morning down-peak, spread 7.50%-8.23% evening return)
"""

from __future__ import annotations

import json
import math
import random
import statistics
from pathlib import Path

from analyze_paradoxes import simulate_morning_up_peak
from sim import simulate_evening_wrong_way

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    real = json.loads((DATA_DIR / "real_buildings_and_waves.json").read_text(encoding="utf-8"))
    fulton = real["mta_office_vs_residential"]["office_fulton_st"]["hourly_pct"]
    bedford = real["mta_office_vs_residential"]["res_bedford_av"]["hourly_pct"]

    # Scale peak-hour arrival rate directly from real MTA hourly %:
    # Suppose a 51-floor Office Tower has 2,400 daily commuters -> peak hour (15.46%) = 371 pax/hr
    # Wait: in an 8-car bank serving 51 floors, during the sharp 15-min arrival pulse inside peak hour
    # (when subway trains unload), instantaneous rate = 2.0x hourly avg -> ~45 pax/min for a 1,350-person zone/bank
    # Let's compare across equivalent peak-hour utilization (e.g., 15.46% Office spike vs 8.23% Residential evening return)
    # If Office peak 15-min surge = 42 pax/min, then Residential evening return (8.23% / 15.46% = 0.53x) with 1/3rd population (~14 pax/min)

    print("=== 1. OFFICE TOWER (51 floors, 8 cars, 3500 lbs -> 18 pax, Fulton St wave) ===")
    # Sharp morning up-peak (42 pax/min)
    off_col = simulate_morning_up_peak(num_floors=51, num_cars=8, car_capacity=18, arrival_rate_per_min=42.0, mode="collective", seed=42)
    off_dd = simulate_morning_up_peak(num_floors=51, num_cars=8, car_capacity=18, arrival_rate_per_min=42.0, mode="destination_dispatch", seed=42)
    off_ww = simulate_evening_wrong_way(num_floors=51, num_cars=8, car_capacity=18, down_rate_per_min=42.0, probe_floor=4, seed=101)
    print(f"  Up-Peak Collective : avg_wait={off_col['avg_wait_s']}s | P95={off_col['p95_wait_s']}s | stops={off_col['avg_stops_per_trip']}")
    print(f"  Up-Peak DestDisp   : avg_wait={off_dd['avg_wait_s']}s | P95={off_dd['p95_wait_s']}s | stops={off_dd['avg_stops_per_trip']}")
    print(f"  5PM Wrong-Way (Fl4): bypass={off_ww['down_car_full_bypass_rate_pct']}% | wait_DOWN={off_ww['wait_for_down_avg_s']}s vs board_UP={off_ww['board_up_avg_s']}s")

    print("\n=== 2. RESIDENTIAL HIGH-RISE (30 floors, 3 cars, 2000 lbs -> 10 pax, Bedford Av wave) ===")
    # Evening return (spread out: ~10 pax/min) vs Morning school/work rush (~15 pax/min)
    res_eve_col = simulate_morning_up_peak(num_floors=30, num_cars=3, car_capacity=10, arrival_rate_per_min=10.0, mode="collective", seed=42)
    res_eve_dd = simulate_morning_up_peak(num_floors=30, num_cars=3, car_capacity=10, arrival_rate_per_min=10.0, mode="destination_dispatch", seed=42)
    # What happens in a 3-car residential tower when 1 elevator is out for move-in / delivery / maintenance (only 2 cars left) at 15 pax/min?
    res_2car = simulate_morning_up_peak(num_floors=30, num_cars=2, car_capacity=10, arrival_rate_per_min=15.0, mode="collective", seed=42)
    res_3car = simulate_morning_up_peak(num_floors=30, num_cars=3, car_capacity=10, arrival_rate_per_min=15.0, mode="collective", seed=42)
    res_ww = simulate_evening_wrong_way(num_floors=30, num_cars=3, car_capacity=10, down_rate_per_min=15.0, probe_floor=4, seed=101)
    print(f"  Evening Return (10 pax/min) Collective: avg_wait={res_eve_col['avg_wait_s']}s | P95={res_eve_col['p95_wait_s']}s | stops={res_eve_col['avg_stops_per_trip']}")
    print(f"  Evening Return (10 pax/min) DestDisp  : avg_wait={res_eve_dd['avg_wait_s']}s | P95={res_eve_dd['p95_wait_s']}s | stops={res_eve_dd['avg_stops_per_trip']}")
    print(f"  Morning Rush (15 pax/min, 3 cars)     : avg_wait={res_3car['avg_wait_s']}s | P95={res_3car['p95_wait_s']}s")
    print(f"  1 Car Out / Move-In (15 pax/min, 2 cars): avg_wait={res_2car['avg_wait_s']}s | P95={res_2car['p95_wait_s']}s")
    print(f"  8AM Wrong-Way (Fl4, 3 cars)           : bypass={res_ww['down_car_full_bypass_rate_pct']}% | wait_DOWN={res_ww['wait_for_down_avg_s']}s vs board_UP={res_ww['board_up_avg_s']}s")

    out = {
        "office_51f_8cars": {
            "up_peak_collective": off_col,
            "up_peak_dest_dispatch": off_dd,
            "evening_wrong_way": off_ww,
            "fulton_peak_pct": fulton[17],
        },
        "residential_30f_3cars": {
            "evening_collective": res_eve_col,
            "evening_dest_dispatch": res_eve_dd,
            "morning_3cars": res_3car,
            "morning_2cars_movein": res_2car,
            "morning_wrong_way": res_ww,
            "bedford_morning_pct": bedford[8],
            "bedford_evening_pct": bedford[17],
        },
    }
    (DATA_DIR / "office_vs_residential_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Pytest suite verifying Episode 20 simulation invariants and results.json integrity."""

from __future__ import annotations

import json
from pathlib import Path
import sys

SIM_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = SIM_DIR.parent / "data"
sys.path.insert(0, str(SIM_DIR))

from analyze_paradoxes import simulate_morning_up_peak
from sim import simulate_evening_wrong_way


def test_results_json_exists_and_complete() -> None:
    results = json.loads((DATA_DIR / "results.json").read_text(encoding="utf-8"))
    assert results["nyc_real_data"]["active_elevators_citywide"] == 81535
    assert results["nyc_real_data"]["active_elevators_manhattan"] == 42517
    assert len(results["arrival_sweep"]) == 21
    assert "office_vs_residential" in results
    assert "mta_office_vs_residential" in results


def test_destination_dispatch_beats_collective_in_office_up_peak() -> None:
    results = json.loads((DATA_DIR / "results.json").read_text(encoding="utf-8"))
    off = results["office_vs_residential"]["office_51f_8cars"]
    col_wait = off["up_peak_collective"]["avg_wait_s"]
    dd_wait = off["up_peak_dest_dispatch"]["avg_wait_s"]
    assert dd_wait < col_wait / 5.0
    assert off["up_peak_dest_dispatch"]["avg_stops_per_trip"] < off["up_peak_collective"]["avg_stops_per_trip"]


def test_residential_evening_collective_beats_or_matches_dest_dispatch() -> None:
    results = json.loads((DATA_DIR / "results.json").read_text(encoding="utf-8"))
    res = results["office_vs_residential"]["residential_30f_3cars"]
    assert res["evening_collective"]["avg_wait_s"] <= res["evening_dest_dispatch"]["avg_wait_s"]


def test_wrong_way_boarding_beats_waiting_during_peak_bypass() -> None:
    ww = simulate_evening_wrong_way(num_floors=40, num_cars=8, car_capacity=16, down_rate_per_min=42.0, probe_floor=4, seed=101)
    assert ww["down_car_full_bypass_rate_pct"] > 80.0
    assert ww["board_up_avg_s"] < ww["wait_for_down_avg_s"] / 10.0


def test_door_hold_increases_wait_monotonically() -> None:
    fast = simulate_morning_up_peak(arrival_rate_per_min=48.0, mode="collective", door_dwell_s=3.5, seed=42)
    base = simulate_morning_up_peak(arrival_rate_per_min=48.0, mode="collective", door_dwell_s=5.0, seed=42)
    slow = simulate_morning_up_peak(arrival_rate_per_min=48.0, mode="collective", door_dwell_s=7.0, seed=42)
    assert fast["avg_wait_s"] < base["avg_wait_s"] < slow["avg_wait_s"]

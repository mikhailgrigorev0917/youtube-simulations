"""Verification tests for Episode 19 empirical math, smooth curves, and tournament."""

from __future__ import annotations

import json
import math
from pathlib import Path

EP_DIR = Path(__file__).resolve().parents[2]
RESULTS_PATH = EP_DIR / "data" / "results.json"
SCENES_DIR = EP_DIR / "scenes"


def load_results() -> dict:
    assert RESULTS_PATH.exists(), f"Missing {RESULTS_PATH}"
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def test_dataset_totals_and_causes() -> None:
    r = load_results()
    meta = r["dataset_meta"]
    assert meta["total_flights_2024"] == 7079061
    assert meta["operated_flights_2024"] == 6965247
    assert meta["cancelled_flights_2024"] == 96315

    shares = r["delay_causes"]["share_of_delay_minutes_pct"]
    assert math.isclose(sum(shares.values()), 100.0, abs_tol=0.05)
    assert 40.0 <= shares["LateAircraftDelay"] <= 41.0
    assert 5.5 <= shares["WeatherDelay"] <= 6.5


def test_smooth_151_curves_valid() -> None:
    r = load_results()
    tod = r["time_of_day_cliff"]["curve_151"]
    gate = r["gate_wait_trap"]["curve_151"]
    assert len(tod) == 151
    assert len(gate) == 151

    for pt in tod:
        for v in pt.values():
            assert v is not None and not math.isnan(v)

    for pt in gate:
        for v in pt.values():
            assert v is not None and not math.isnan(v)

    # Gate hazard trap must be strictly increasing across t=0 -> t=60 -> t=180
    g0 = gate[0]["mean_remaining_min"]
    g60 = next(p["mean_remaining_min"] for p in gate if abs(p["waited_min"] - 60.0) < 0.7)
    g180 = gate[-1]["mean_remaining_min"]
    assert g0 < g60 < g180


def test_tournament_ordering_and_cdfs() -> None:
    r = load_results()
    tour = r["traveler_tournament"]
    assert tour["n_trips_per_strategy"] == 50000
    by_id = {s["id"]: s for s in tour["strategies"]}
    assert len(by_id) == 4

    for s in tour["strategies"]:
        assert len(s["cdf_curve_151"]) == 151
        ys = [pt["pct_arrived"] for pt in s["cdf_curve_151"]]
        assert all(ys[i] <= ys[i + 1] for i in range(len(ys) - 1))

    assert by_id["data_driven"]["on_time_within_30m_pct"] > by_id["morning_gatesitter"]["on_time_within_30m_pct"]
    assert by_id["morning_gatesitter"]["on_time_within_30m_pct"] > by_id["evening_tight"]["on_time_within_30m_pct"]
    assert by_id["data_driven"]["p95_delay_min"] < by_id["morning_gatesitter"]["p95_delay_min"]
    assert by_id["data_driven"]["p95_delay_min"] < by_id["evening_tight"]["p95_delay_min"]


def test_scene_specs_generated() -> None:
    expected = [
        "01-cold-open.json",
        "02-weather-myth.json",
        "03-domino-cascade.json",
        "04-gate-wait-trap.json",
        "05-schedule-padding.json",
        "06-traveler-tournament.json",
        "07-three-flight-rules.json",
        "08-outro-cliffhanger.json",
    ]
    for fname in expected:
        p = SCENES_DIR / fname
        assert p.exists(), f"Missing scene spec {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert "compositionId" in data and "durationInFrames" in data

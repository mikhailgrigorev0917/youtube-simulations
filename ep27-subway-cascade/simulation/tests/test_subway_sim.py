"""Unit tests verifying physical invariants and curve density for ep27 DeKalb simulator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parent.parent
EP_DIR = SIM_DIR.parent
sys.path.insert(0, str(SIM_DIR))

from simulator import REGIMES, simulate_cascade
from topology import STATIONS, total_peak_tph


def test_zero_jam_baseline_is_stable():
    r = simulate_cascade(REGIMES["baseline_interlined"], jam_minutes=0.0, seed=42)
    assert r["peak_delayed_trains"] == 0.0
    assert r["min_otp_pct"] >= 99.0
    assert r["recovery_minutes"] == 0


def test_hero_jam_creates_multi_hour_cascade():
    r = simulate_cascade(REGIMES["baseline_interlined"], jam_minutes=15.0, seed=42)
    assert r["recovery_minutes"] >= 150, f"Expected multi-hour cascade, got {r['recovery_minutes']}m"
    assert r["peak_delayed_trains"] >= 15.0
    assert r["delay_commuter_hours"] > 5000


def test_cross_line_spillover_exists_when_interlined():
    r = simulate_cascade(REGIMES["baseline_interlined"], jam_minutes=15.0, seed=42)
    assert r["peak_non_jam_corridor_delayed"] > 5.0


def test_deinterlining_eliminates_cross_corridor_contagion():
    r = simulate_cascade(REGIMES["deinterlined_weld_switch"], jam_minutes=15.0, seed=42)
    assert r["peak_non_jam_corridor_delayed"] == 0.0, (
        f"Welded switch must isolate non-jammed corridor, got {r['peak_non_jam_corridor_delayed']}"
    )
    assert r["transfer_penalty_hours"] > 0.0


def test_deinterlining_beats_cbtc_only_even_with_transfer_penalty():
    base = simulate_cascade(REGIMES["baseline_interlined"], jam_minutes=15.0, seed=42)
    cbtc = simulate_cascade(REGIMES["cbtc_only"], jam_minutes=15.0, seed=42)
    weld = simulate_cascade(REGIMES["deinterlined_weld_switch"], jam_minutes=15.0, seed=42)
    both = simulate_cascade(REGIMES["cbtc_plus_deinterlined"], jam_minutes=15.0, seed=42)

    assert cbtc["delay_commuter_hours"] < base["delay_commuter_hours"]
    assert weld["delay_commuter_hours"] < cbtc["delay_commuter_hours"]
    assert weld["net_commuter_hours"] < base["net_commuter_hours"]
    assert both["recovery_minutes"] <= weld["recovery_minutes"]


def test_utilization_phase_transition_is_monotonic():
    low = simulate_cascade(REGIMES["baseline_interlined"], jam_minutes=15.0, utilization_override=0.50)
    mid = simulate_cascade(REGIMES["baseline_interlined"], jam_minutes=15.0, utilization_override=0.75)
    high = simulate_cascade(REGIMES["baseline_interlined"], jam_minutes=15.0, utilization_override=0.92)
    assert low["recovery_minutes"] < mid["recovery_minutes"] < high["recovery_minutes"]
    assert high["recovery_minutes"] >= 2.0 * low["recovery_minutes"]


def test_determinism_same_seed():
    r1 = simulate_cascade(REGIMES["baseline_interlined"], jam_minutes=15.0, seed=123)
    r2 = simulate_cascade(REGIMES["baseline_interlined"], jam_minutes=15.0, seed=123)
    assert r1["recovery_minutes"] == r2["recovery_minutes"]
    assert r1["delay_commuter_hours"] == r2["delay_commuter_hours"]
    assert r1["curves"]["total_delayed_trains"] == r2["curves"]["total_delayed_trains"]


def test_jam_duration_monotonic():
    d10 = simulate_cascade(REGIMES["baseline_interlined"], jam_minutes=10.0, seed=42)
    d15 = simulate_cascade(REGIMES["baseline_interlined"], jam_minutes=15.0, seed=42)
    d30 = simulate_cascade(REGIMES["baseline_interlined"], jam_minutes=30.0, seed=42)
    assert d10["delay_commuter_hours"] < d15["delay_commuter_hours"] < d30["delay_commuter_hours"]


def test_topology_has_three_boroughs_and_36_stations():
    boroughs = {s.borough for s in STATIONS}
    assert boroughs == {"Brooklyn", "Manhattan", "Queens"}
    assert len(STATIONS) == 36
    assert 35.0 <= total_peak_tph() <= 40.0


def test_results_json_curve_density_ge_120():
    results_path = EP_DIR / "data" / "results.json"
    assert results_path.exists(), "Run run_all.py before pytest"
    data = json.loads(results_path.read_text(encoding="utf-8"))
    assert len(data["hero_run"]["curves"]["minutes"]) >= 120
    assert len(data["utilization_sweep"]["rhos"]) >= 120
    assert len(data["monte_carlo_4000"]["fan_curve"]["minutes"]) >= 120
    for key, reg in data["sensitivity_regimes"].items():
        assert len(reg["curves"]["minutes"]) >= 120, f"Regime {key} curve too coarse"

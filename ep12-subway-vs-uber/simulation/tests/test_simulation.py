import json
from pathlib import Path


def _load_results() -> dict:
    res_path = Path(__file__).resolve().parents[2] / "data" / "results.json"
    return json.loads(res_path.read_text(encoding="utf-8"))


def test_inspection_paradox_integrity():
    data = _load_results()
    insp = data["inspection_paradox"]
    mu = insp["scheduled_headway_min"]
    cv_sq = insp["bunched_cv_squared"]

    assert mu == 6.0
    assert insp["naive_expected_wait_min"] == 3.0
    # Feller identity: E[W] = (mu / 2) * (1 + CV^2)
    feller_formula = (mu / 2.0) * (1.0 + cv_sq)
    assert abs(insp["bunched_expected_wait_min"] - feller_formula) < 0.05
    # With CV > 1, expected wait exceeds the entire 6-minute scheduled headway
    assert insp["bunched_expected_wait_min"] > mu
    assert abs(insp["mc_empirical_wait_min"] - insp["bunched_expected_wait_min"]) < 0.15
    assert len(insp["cv_sweep"]) == 151


def test_eta_mirage_and_transfer_tail_inversion():
    data = _load_results()
    eta = data["eta_mirage"]
    assert eta["actual_median_pickup_min"] > eta["app_preview_median_min"] * 2.0
    assert len(eta["eta_density_x_min"]) == 151
    assert len(eta["preview_pdf"]) == 151
    assert len(eta["actual_pdf"]) == 151

    t_inv = data["transfer_tail_inversion"]
    r0 = t_inv["regimes"]["0_transfers"]
    r2 = t_inv["regimes"]["2_transfers"]
    # 0 transfers: subway beats Uber in both mean and 95th percentile
    assert r0["subway_mean_min"] < r0["uber_mean_min"]
    assert r0["subway_p95_min"] < r0["uber_p95_min"]
    # 2 transfers: subway is STILL faster on mean, yet LOSES on 95th-percentile tail!
    assert r2["subway_mean_min"] < r2["uber_mean_min"]
    assert r2["subway_p95_min"] > r2["uber_p95_min"] + 5.0
    assert r2["subway_late_pct"] > r2["uber_late_pct"] * 2.0
    assert 70.0 < t_inv["crossover_percentile"] < 95.0
    assert len(t_inv["time_grid_min"]) == 151
    assert len(t_inv["cdf_2t_subway_pct"]) == 151


def test_bpr_deadhead_braess_and_hazard():
    data = _load_results()
    bpr = data["deadhead_bpr_phase_transition"]
    assert bpr["deadhead_share_at_85k_pct"] > 38.0
    assert bpr["pickup_time_saved_min"] > 2.0
    assert bpr["drive_time_added_min"] > 15.0
    assert bpr["net_door_to_door_penalty_min"] > 12.0
    assert len(bpr["curve"]) == 151
    # Optimal fleet minimizes total trip time well before 85k saturation
    totals = [pt["total_min"] for pt in bpr["curve"]]
    assert bpr["optimal_fleet_size"] < 35000
    assert totals[-1] > min(totals) + 15.0

    braess = data["braess_and_shift_dip"]
    assert braess["broadway_closed_speed_mph"] > braess["broadway_open_speed_mph"]
    assert braess["speed_gain_pct"] > 15.0
    assert braess["shift_supply_drop_pct"] > 20.0
    assert len(braess["hourly_curve_151"]) == 151

    hz = data["hazard_rate_stopping"]
    # Wait first drops (increasing hazard for normal headway) then inflects upward past 8 min (decreasing hazard)
    assert hz["expected_rem_wait_at_t4_min"] < hz["expected_wait_at_t0_min"]
    assert hz["expected_rem_wait_at_t10_min"] > hz["expected_wait_at_t0_min"] + 3.0
    assert len(hz["curve_151"]) == 151


def test_tournament_dominance():
    data = _load_results()
    tourn = data["tournament_summary"]
    by_id = {b["bot_id"]: b for b in tourn}

    assert len(tourn) == 5
    quant = by_id["transit_quant"]
    purist = by_id["subway_purist"]
    bailer = by_id["sunk_bailer"]
    vip = by_id["uber_vip"]

    assert quant["mean_time_min"] < purist["mean_time_min"]
    assert quant["p95_time_min"] < purist["p95_time_min"] - 10.0
    assert quant["p95_time_min"] < bailer["p95_time_min"] - 15.0
    assert quant["late_rate_pct"] < 1.5
    assert quant["avg_cost_usd"] < vip["avg_cost_usd"] * 0.25
    assert quant["oracle_match_pct"] > 80.0
    assert len(quant["cdf_151"]) == 151

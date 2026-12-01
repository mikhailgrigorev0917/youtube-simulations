import json
from pathlib import Path


def test_monkey_experiment_integrity():
    res_path = Path(__file__).resolve().parents[2] / "data" / "results.json"
    data = json.loads(res_path.read_text(encoding="utf-8"))
    m = data["monkey_experiment"]

    assert m["n_bots"] == 1000
    assert m["in_sample_days"] == 252
    assert m["out_of_sample_days"] == 252
    assert m["winner_is_sharpe"] > 3.0
    assert m["winner_is_return_pct"] > 50.0
    assert m["top10_mean_is_sharpe"] > 2.5
    assert m["top10_mean_oos_sharpe"] < 0.8
    assert len(m["sampled_curves"]) == 18
    assert len(m["sampled_curves"][0]["points"]) == 151
    assert len(m["k_scaling"]) == 5
    # Expected max Sharpe scales strictly monotonically with K
    sharpes = [row["expected_max_sharpe"] for row in m["k_scaling"]]
    assert sharpes == sorted(sharpes)


def test_false_discovery_matrix_integrity():
    res_path = Path(__file__).resolve().parents[2] / "data" / "results.json"
    data = json.loads(res_path.read_text(encoding="utf-8"))
    f = data["false_discovery_matrix"]

    assert f["total_hypotheses"] == 1000
    assert f["true_alpha_count"] + f["noise_count"] == 1000
    assert f["true_positives"] + f["false_negatives"] == f["true_alpha_count"]
    assert f["false_positives"] + f["true_negatives"] == f["noise_count"]
    assert f["total_passing_backtest"] == f["true_positives"] + f["false_positives"]
    assert f["false_discovery_rate_pct"] > 70.0
    assert len(f["dot_grid"]) == 1000


def test_parameter_sweep_overfit():
    res_path = Path(__file__).resolve().parents[2] / "data" / "results.json"
    data = json.loads(res_path.read_text(encoding="utf-8"))
    sweep = data["parameter_sweep"]

    assert len(sweep) == 5
    # In-sample Sharpe rises with parameters d=1..5 while OOS Sharpe decays
    assert sweep[-1]["in_sample_sharpe"] > sweep[0]["in_sample_sharpe"] + 1.0
    assert sweep[-1]["out_of_sample_sharpe"] < sweep[0]["out_of_sample_sharpe"]
    assert sweep[-1]["out_of_sample_return_pct"] < 0.0


def test_dsr_and_tournament_ordering():
    res_path = Path(__file__).resolve().parents[2] / "data" / "results.json"
    data = json.loads(res_path.read_text(encoding="utf-8"))
    dsr = data["deflated_sharpe_curve"]
    tourn = data["tournament_summary"]

    # Deflated probability strictly decreases as trial count K increases
    probs = [row["deflated_prob_genuine_pct"] for row in dsr]
    assert probs == sorted(probs, reverse=True)
    assert probs[0] > 95.0
    assert probs[-1] < 10.0

    by_id = {b["bot_id"]: b for b in tourn}
    assert by_id["structural_quant"]["oos_median_sharpe"] > 0.8
    assert by_id["structural_quant"]["median_final_wealth"] > 1080.0
    assert by_id["guru_5param"]["median_final_wealth"] < 950.0
    assert by_id["chart_miner"]["median_final_wealth"] < 980.0
    assert by_id["structural_quant"]["median_final_wealth"] > by_id["test_tweaker"]["median_final_wealth"]
    assert len(by_id["structural_quant"]["sample_equity_curve"]) == 150

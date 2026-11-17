import json
from pathlib import Path


def test_dead_zone_decomposition():
    res_path = Path(__file__).resolve().parents[2] / "data" / "results.json"
    data = json.loads(res_path.read_text(encoding="utf-8"))
    f = data["friction_anatomy"]

    assert round(f["ny_half_spread_usd"] + f["ff_half_spread_usd"] + f["fx_half_spread_usd"], 4) == f["total_half_spreads_usd"]
    assert round(f["ny_taker_fee_usd"] + f["ff_taker_fee_usd"] + f["fx_taker_fee_usd"], 4) == f["total_taker_fees_usd"]
    assert round(f["total_half_spreads_usd"] + f["total_taker_fees_usd"], 4) == f["dead_zone_threshold_usd"]
    assert f["dead_zone_threshold_usd"] == 0.10
    assert f["dead_zone_full_width_usd"] == 0.20


def test_canonical_bid_ask_examples():
    res_path = Path(__file__).resolve().parents[2] / "data" / "results.json"
    data = json.loads(res_path.read_text(encoding="utf-8"))
    ex = data["canonical_example"]

    # Case 1: Inside Dead Zone (+$0.07 jump -> -$0.03 net loss)
    c1 = ex["inside_dead_zone_case"]
    assert round(c1["ny_bid_usd"] - c1["ff_ask_usd_equiv"], 4) == c1["raw_bid_ask_overlap"]
    assert round(c1["raw_bid_ask_overlap"] + c1["fx_half_spread"] + c1["three_taker_fees"], 4) == c1["net_pnl_per_share"]
    assert c1["net_pnl_per_share"] == -0.03

    # Case 2: True Risk-Free Arbitrage (+$0.25 jump -> +$0.15 net profit per share)
    c2 = ex["risk_free_arb_case"]
    assert round(c2["ny_bid_usd"] - c2["ff_ask_usd_equiv"], 4) == c2["raw_bid_ask_overlap"]
    assert round(c2["raw_bid_ask_overlap"] + c2["fx_half_spread"] + c2["three_taker_fees"], 4) == c2["net_pnl_per_share"]
    assert c2["net_pnl_per_share"] == 0.15
    assert round(c2["net_pnl_per_share"] * c2["lot_size_shares"], 2) == c2["net_pnl_per_lot"]


def test_tournament_ordering():
    res_path = Path(__file__).resolve().parents[2] / "data" / "results.json"
    data = json.loads(res_path.read_text(encoding="utf-8"))
    pnl = data["final_pnl"]

    assert pnl["naive_mid_bot"] < 0
    assert pnl["slow_sniper_15ms"] < 0
    assert pnl["fast_sniper_hft"] > 1000
    assert pnl["maker_hedge_quant"] > pnl["fast_sniper_hft"]

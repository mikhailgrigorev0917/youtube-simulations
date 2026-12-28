import json
from pathlib import Path
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
RESULTS_PATH = ROOT_DIR / "data" / "results.json"


def test_results_exists_and_valid():
    assert RESULTS_PATH.exists(), "results.json must exist"
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    assert data["meta"]["sp500_days"] == 19353
    assert data["sp500_ath_forward"]["ath_days"] == 1538


def test_ath_beats_non_ath_forward():
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    h = data["sp500_ath_forward"]["horizons"]
    for k in ("1y", "3y", "5y"):
        assert h[k]["ath_mean_pct"] > h[k]["non_ath_mean_pct"]
        assert h[k]["ath_win_rate_pct"] >= h[k]["non_ath_win_rate_pct"]


def test_dca_beats_buy_the_dip_across_assets():
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    for asset in ("sp500", "gold", "btc", "nikkei"):
        d = data["dca_vs_dip"][asset]
        assert d["dips"]["dip_10_zero_cash"]["vs_dca_pct"] < 0
        assert d["dips"]["dip_20_zero_cash"]["vs_dca_pct"] < 0


def test_curves_are_151_points():
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    assert len(data["sp500_lump_sum_wait"]["concrete_example_2013"]["sp500_curve_151"]) == 151
    for asset in ("sp500", "nasdaq", "gold", "btc", "nikkei"):
        curves = data["dca_vs_dip"][asset]["curves_151"]
        assert len(curves["dca"]) == 151
        assert len(curves["dip_10"]) == 151
        assert len(curves["dip_20"]) == 151
        assert len(curves["god"]) == 151

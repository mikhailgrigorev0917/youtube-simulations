"""Unit tests for Episode 15 Turtle Breakout Decay simulation."""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

SIM_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM_DIR))

from backtest import (  # noqa: E402
    run_causal_turtle,
    run_clean_close_turtle,
    run_intraday_donchian_vs_fade,
)


def _make_synthetic_ohlc(n: int = 160, seed: int = 42) -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0005, 0.015, n)
    close = 100.0 * np.exp(np.cumsum(rets))
    spread = np.abs(rng.normal(0.008, 0.004, n))
    high = close * (1.0 + spread)
    low = close * (1.0 - spread)
    op = close * (1.0 + rng.normal(0, 0.003, n))
    return pd.DataFrame({"Open": op, "High": high, "Low": low, "Close": close}, index=idx)


def test_zero_lookahead_bias() -> None:
    """Altering future bars at t>=80 must never change executed weights at bars <=80 across all engines."""
    df = _make_synthetic_ohlc(160, seed=11)
    _, w_orig, _, _ = run_causal_turtle(df, entry_win=20, exit_win=10, cost_bps=2.0, exec_lag=1)
    _, wc_orig, _ = run_clean_close_turtle(df["Close"], entry_win=20, exit_win=10, cost_bps=2.0, exec_lag=1)

    df_mod = df.copy()
    df_mod.iloc[80:, df_mod.columns.get_loc("Close")] *= 1.8
    df_mod.iloc[80:, df_mod.columns.get_loc("High")] *= 1.8
    df_mod.iloc[80:, df_mod.columns.get_loc("Low")] *= 1.8

    _, w_mod, _, _ = run_causal_turtle(df_mod, entry_win=20, exit_win=10, cost_bps=2.0, exec_lag=1)
    _, wc_mod, _ = run_clean_close_turtle(df_mod["Close"], entry_win=20, exit_win=10, cost_bps=2.0, exec_lag=1)
    assert np.allclose(w_orig.iloc[:81].values, w_mod.iloc[:81].values)
    assert np.allclose(wc_orig.iloc[:81].values, wc_mod.iloc[:81].values)

    r_l2_orig, w_l2_orig = run_intraday_donchian_vs_fade(df, 20, 10, 0.0, exec_lag=2, fade=False)
    r_l2_mod, w_l2_mod = run_intraday_donchian_vs_fade(df_mod, 20, 10, 0.0, exec_lag=2, fade=False)
    assert np.allclose(w_l2_orig.iloc[:82].values, w_l2_mod.iloc[:82].values)
    assert np.allclose(r_l2_orig.iloc[:80].values, r_l2_mod.iloc[:80].values)


def test_monotonic_friction_impact() -> None:
    """Higher transaction costs must monotonically reduce cumulative return."""
    df = _make_synthetic_ohlc(240, seed=9)
    eqs = []
    for bps in (0.0, 2.0, 5.0, 10.0):
        r, _, tr, _ = run_causal_turtle(df, entry_win=15, exit_win=7, cost_bps=bps, exec_lag=1)
        assert len(tr) >= 1
        eqs.append((1.0 + r).prod())
    assert eqs[0] > eqs[1] > eqs[2] > eqs[3]


def test_results_json_validity_and_micro_window() -> None:
    res_path = SIM_DIR.parent / "data" / "results.json"
    assert res_path.exists(), "results.json must be generated before running tests"
    data = json.loads(res_path.read_text(encoding="utf-8"))

    # Calendar integrity check (no outer-join 48.37y inflation)
    yrs_46 = data["macro_portfolio_46y"]["sys1_2bps_10v_full"]["years"]
    assert 46.0 <= yrs_46 <= 47.5, f"Expected 46-47.5 calendar years, got {yrs_46}"

    # Density checks for smooth spline plotting (150+ points)
    assert len(data["macro_46y_series"]) >= 180
    assert len(data["portfolio_8asset_series"]) >= 180
    assert len(data["rolling_sharpe_series"]) >= 150
    assert len(data["btc_series"]) >= 150
    assert len(data["intraday_1h_series"]) >= 180
    assert len(data["gold_1h_series"]) >= 180

    # Clean single-trade 1991 DXY micro-window verification: strictly 1 entry + 1 exit
    micro = data["micro_trade_1991_dxy"]
    assert len(micro) >= 60
    assert micro[0]["pos"] == 0
    assert micro[-1]["pos"] == 0
    transitions = sum(1 for i in range(1, len(micro)) if micro[i]["pos"] != micro[i - 1]["pos"])
    assert transitions == 2, f"Expected strictly 1 entry + 1 exit (2 transitions), got {transitions}"
    assert micro[-1]["cum_pnl_pct"] > 5.0

    # Modern SPY whipsaw verification: multiple stop-outs / negative net return
    whipsaw = data["whipsaw_window_spy"]
    assert len(whipsaw) >= 50
    assert whipsaw[-1]["cum_pnl_pct"] < -2.0

    # Intraday lag-2 liquidity sweep check: SPY 1h Breakout loses while Fade profits
    spy_bo = data["intraday_microscope"]["spy_1h"]["breakout"]["2bps_lag2"]
    spy_fd = data["intraday_microscope"]["spy_1h"]["fade_sweep"]["2bps_lag2"]
    gold_bo = data["intraday_microscope"]["gold_1h"]["breakout"]["2bps_lag2"]
    assert spy_bo["total_return_pct"] < 0.0
    assert spy_fd["total_return_pct"] > 20.0
    assert gold_bo["total_return_pct"] > 50.0

    # Ensure no NaN/Inf in exported chart rows
    for row in data["macro_46y_series"]:
        assert all(np.isfinite(row[k]) for k in ("dxy_sys1", "nasdaq_sys1", "sp500_sys1", "macro4_sys1_10v", "macro4_sys2_10v", "macro4_sys1_dd_pct"))
    for row in data["portfolio_8asset_series"]:
        assert all(np.isfinite(row[k]) for k in ("spy_sys1_10v", "port8_sys1_0bps_10v", "port8_sys1_2bps_10v", "port8_sys2_2bps_10v"))

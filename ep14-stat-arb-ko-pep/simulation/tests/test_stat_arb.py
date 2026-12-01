"""Unit tests for Episode 14 Statistical Arbitrage simulation."""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

SIM_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM_DIR))

from backtest import (  # noqa: E402
    run_basket_statarb,
    run_causal_zscore_positions,
    run_ko_pep_log_ratio,
    run_ko_pep_ols_beta,
    run_single_vs_basket,
)


def test_zero_lookahead_bias() -> None:
    """Changing a future price at t+1 must not alter position at t."""
    idx = pd.date_range("2020-01-01", periods=100, freq="B")
    rng = np.random.default_rng(42)
    s1 = pd.Series(50.0 * np.exp(np.cumsum(rng.normal(0, 0.01, 100))), index=idx)
    s2 = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, 100))), index=idx)

    _, pos_orig, _ = run_ko_pep_log_ratio(s1, s2, lookback=20, entry_z=1.5, exit_z=0.5)
    s1_mod = s1.copy()
    s1_mod.iloc[80] *= 2.5  # shock at t=80
    _, pos_mod, _ = run_ko_pep_log_ratio(s1_mod, s2, lookback=20, entry_z=1.5, exit_z=0.5)

    # Positions up to and including t=80 depend strictly on z[<=79], so pos[0..80] must be identical
    assert (pos_orig.iloc[:81] == pos_mod.iloc[:81]).all()

    # OLS beta must also be strictly causal before t=80
    ols_orig = run_ko_pep_ols_beta(s1, s2, lookback=20, entry_z=1.5, exit_z=0.5)
    ols_mod = run_ko_pep_ols_beta(s1_mod, s2, lookback=20, entry_z=1.5, exit_z=0.5)
    assert np.allclose(ols_orig.iloc[:80].values, ols_mod.iloc[:80].values)


def test_causal_state_machine_bounds() -> None:
    idx = pd.date_range("2020-01-01", periods=10, freq="B")
    z = pd.Series([0.0, 0.0, 2.5, 1.0, 0.2, -2.5, -1.0, 0.0, 0.0, 0.0], index=idx)
    pos = run_causal_zscore_positions(z, entry_z=2.0, exit_z=0.5)
    assert pos.iloc[2] == 0.0  # z[2]=2.5 only acts at t=3
    assert pos.iloc[3] == -1.0
    assert pos.iloc[4] == -1.0  # z[3]=1.0 > 0.5 stays short
    assert pos.iloc[5] == 0.0   # z[4]=0.2 <= 0.5 exits


def test_monotonic_fee_drag_and_single_vs_basket() -> None:
    idx = pd.date_range("2020-01-01", periods=150, freq="B")
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {t: 100.0 * np.exp(np.cumsum(rng.normal(0, 0.012, 150))) for t in ["KO", "PEP", "PG"]},
        index=idx,
    )
    r0, _ = run_basket_statarb(df, lookback=15, entry_z=1.2, exit_z=0.2, cost_bps=0.0, borrow_ann=0.0)
    r2, _ = run_basket_statarb(df, lookback=15, entry_z=1.2, exit_z=0.2, cost_bps=2.0, borrow_ann=0.005)
    r5, _ = run_basket_statarb(df, lookback=15, entry_z=1.2, exit_z=0.2, cost_bps=5.0, borrow_ann=0.005)
    eq0 = (1 + r0).prod()
    eq2 = (1 + r2).prod()
    eq5 = (1 + r5).prod()
    assert eq0 > eq2 > eq5

    rs, pos_s = run_single_vs_basket(df, "KO", lookback=15, entry_z=1.2, exit_z=0.2, cost_bps=2.0, borrow_ann=0.005)
    assert len(rs) == 150
    assert set(pos_s.unique()).issubset({-1.0, 0.0, 1.0})


def test_results_json_density_and_validity() -> None:
    res_path = SIM_DIR.parent / "data" / "results.json"
    assert res_path.exists(), "results.json must be generated before testing"
    data = json.loads(res_path.read_text(encoding="utf-8"))
    assert len(data["ko_pep_equity_series"]) >= 180
    assert len(data["basket_equity_series"]) >= 180
    assert len(data["rolling_sharpe_series"]) >= 180
    assert len(data["intraday_1m_series"]) >= 180
    assert len(data["intraday_5m_series"]) >= 180

    # Clean 1998 single-trade verification
    micro = data["micro_trade_1998"]
    assert len(micro) >= 60
    assert micro[0]["pos"] == 0
    assert micro[-1]["pos"] == 0
    transitions = sum(1 for i in range(1, len(micro)) if micro[i]["pos"] != micro[i - 1]["pos"])
    assert transitions == 2, f"Expected exactly 1 entry and 1 exit in micro_trade_1998, got {transitions}"
    assert micro[-1]["cum_pnl_0bps"] > 7.0

    # Lag-2 intraday bounce check: 1m collapses, 5m survives
    m1_lag2 = data["intraday_summary"]["1m"]["basket_lb30"]["0bps_lag2"]["return_pct"]
    m5_lag2 = data["intraday_summary"]["5m"]["basket_lb30"]["0bps_lag2"]["return_pct"]
    assert m1_lag2 < 0.1
    assert m5_lag2 > 0.5

    # Structural cointegration & drawdown anatomy presence
    assert len(data["cointegration_by_era"]) == 3
    assert "ko_pep_2bps" in data["drawdown_anatomy"]
    assert "ko_vs_basket_60_2bps" in data["drawdown_anatomy"]
    assert len(data["single_vs_basket_summary"]) == 7

    for row in data["ko_pep_equity_series"]:
        assert np.isfinite(row["ideal_0bps"]) and np.isfinite(row["ratio"]) and np.isfinite(row["dd_2bps_pct"])
    for row in data["intraday_1m_series"]:
        assert np.isfinite(row["basket_0bps_pct"]) and np.isfinite(row["basket_lag2_0bps_pct"])
    for row in data["intraday_5m_series"]:
        assert np.isfinite(row["basket_0bps_pct"]) and np.isfinite(row["basket_lag2_0bps_pct"]) and np.isfinite(row["basket_1bps_pct"])

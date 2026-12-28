"""Unit tests for Episode 16 Turn-of-the-Month & Institutional Front-Running simulation."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

SIM_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM_DIR))

from backtest import (  # noqa: E402
    DATA_DIR,
    apply_position_returns,
    compute_causal_rebalance_positions,
    load_ohlc,
    run_intraday_tom_fade,
    tag_month_days,
)


def _make_synthetic_daily_pair(n_months: int = 8, seed: int = 16) -> tuple[pd.Series, pd.Series]:
    idx = pd.bdate_range("2022-01-03", periods=n_months * 21)
    rng = np.random.default_rng(seed)
    spy_ret = pd.Series(rng.normal(0.0004, 0.011, len(idx)), index=idx)
    tlt_ret = pd.Series(rng.normal(0.0001, 0.009, len(idx)), index=idx)
    return spy_ret, tlt_ret


def test_zero_lookahead_rebalance_signal() -> None:
    """Mutating Day -1 returns must never alter the causal MTD rebalance weight executed on Day -1."""
    spy_ret, tlt_ret = _make_synthetic_daily_pair(8, seed=101)
    pos_orig, rdf_orig = compute_causal_rebalance_positions(spy_ret, tlt_ret)

    spy_mut = spy_ret.copy()
    tlt_mut = tlt_ret.copy()
    # Flip every Day -1 return wildly (+25% / -25%) after the Day -2 close cutoff
    for dt_str in rdf_orig["date"]:
        ts = pd.Timestamp(dt_str)
        spy_mut.loc[ts] = -0.25 if spy_mut.loc[ts] >= 0 else 0.25
        tlt_mut.loc[ts] = 0.20

    pos_mut, _ = compute_causal_rebalance_positions(spy_mut, tlt_mut)
    assert np.allclose(pos_orig.values, pos_mut.values), "Day -1 signal leaked future Day -1 price info!"


def test_zero_lookahead_intraday_lags() -> None:
    """Altering future intraday bars at t>=120 must never change lag-1 or lag-2 weights before t+lag."""
    tlt_1h = load_ohlc(DATA_DIR / "intraday" / "tlt_1h.csv").iloc[:300].copy()
    r1_orig, p1_orig = run_intraday_tom_fade(tlt_1h, exec_lag=1, cost_bps=0.0)
    r2_orig, p2_orig = run_intraday_tom_fade(tlt_1h, exec_lag=2, cost_bps=0.0)

    tlt_mod = tlt_1h.copy()
    tlt_mod.iloc[120:, tlt_mod.columns.get_loc("Close")] *= 1.75

    r1_mod, p1_mod = run_intraday_tom_fade(tlt_mod, exec_lag=1, cost_bps=0.0)
    r2_mod, p2_mod = run_intraday_tom_fade(tlt_mod, exec_lag=2, cost_bps=0.0)

    assert np.allclose(p1_orig.iloc[:121].values, p1_mod.iloc[:121].values)
    assert np.allclose(r1_orig.iloc[:120].values, r1_mod.iloc[:120].values)
    assert np.allclose(p2_orig.iloc[:122].values, p2_mod.iloc[:122].values)
    assert np.allclose(r2_orig.iloc[:120].values, r2_mod.iloc[:120].values)


def test_monotonic_friction_impact() -> None:
    """Higher transaction costs must monotonically lower net equity on SPY TOM and TLT cycle."""
    ds = tag_month_days(load_ohlc(DATA_DIR / "daily" / "spy.csv"))
    dt = tag_month_days(load_ohlc(DATA_DIR / "daily" / "tlt.csv"))

    tom4 = ((ds["td_end"] == -1) | (ds["td_start"] <= 3)).astype(float)
    spy_eqs = [(1.0 + apply_position_returns(ds["ret"], tom4, float(bps))).prod() for bps in (0, 2, 5, 10)]
    assert spy_eqs[0] > spy_eqs[1] > spy_eqs[2] > spy_eqs[3]

    t_pos = pd.Series(0.0, index=dt.index)
    t_pos[dt["td_end"].isin([-2, -1])] = 1.0
    t_pos[dt["td_start"].isin([1, 2, 3])] = -1.0
    tlt_eqs = [(1.0 + apply_position_returns(dt["ret"], t_pos, float(bps))).prod() for bps in (0, 2, 5, 10)]
    assert tlt_eqs[0] > tlt_eqs[1] > tlt_eqs[2] > tlt_eqs[3]


def test_results_json_integrity_and_micro_windows() -> None:
    res_path = DATA_DIR / "results.json"
    assert res_path.exists(), "results.json must be generated before running tests"
    data = json.loads(res_path.read_text(encoding="utf-8"))

    # 1. Calendar longevity check (1950-2026)
    yrs_77 = data["sp500_77y"]["eras"]["full_1950_2026"]["strategies"]["buy_and_hold"]["raw_0bps"]["years"]
    assert 76.0 <= yrs_77 <= 77.5, f"Expected 76-77.5 calendar years, got {yrs_77}"

    # 2. Spline density checks (>=180 / >=150 points for smooth Fritsch-Carlson rendering)
    assert len(data["sp500_77y_series"]) >= 180
    assert len(data["era3_2006_2026_series"]) >= 180
    assert len(data["rolling_sharpe_series"]) >= 180
    assert len(data["iwm_duel_series"]) >= 180
    assert len(data["tlt_cycle_series"]) >= 180
    assert len(data["rebalance_switch_series"]) >= 150

    # 3. Clean single-entry/single-exit 1987 micro-window check
    m87 = data["micro_trade_1987"]
    assert len(m87) >= 20
    assert m87[0]["pos"] == 0
    assert m87[-1]["pos"] == 0
    transitions = sum(1 for i in range(1, len(m87)) if m87[i]["pos"] != m87[i - 1]["pos"])
    assert transitions == 2, f"Expected strictly 1 entry + 1 exit (2 transitions), got {transitions}"
    assert m87[-1]["cum_pnl_pct"] > 3.0

    # 4. Modern Jan 2024 rebalance ambush verification
    m24 = data["micro_trade_2024"]
    assert m24["rebalance_day_date"] == "2024-01-31"
    assert m24["rebalance_day_spy_ret_pct"] < -1.0
    assert m24["rebalance_day_tlt_ret_pct"] > 0.5

    # 5. Core statistical & migration invariants
    e1_t4 = data["sp500_77y"]["eras"]["era1_1950_1987"]["strategies"]["classic_tom4"]
    e3_t4 = data["sp500_77y"]["eras"]["era3_2006_2026"]["strategies"]["classic_tom4"]
    e3_fr = data["sp500_77y"]["eras"]["era3_2006_2026"]["strategies"]["front_run"]
    assert e1_t4["t_stat_vs_zero"] > 5.0
    assert e1_t4["share_of_log_return_pct"] > 80.0
    assert e3_fr["vol10_0bps"]["sharpe_ratio"] > e3_t4["vol10_0bps"]["sharpe_ratio"]

    reb = data["pension_rebalance_60_40"]
    assert reb["spread_bps"] > 35.0
    assert reb["p_value"] < 0.005

    tlt_2b = data["bond_mirror_and_intraday"]["tlt_2002_2026"]["cycle_strategy_sweep"]["2bps"]
    assert tlt_2b["sharpe_ratio"] > 0.5

    # 6. Zero NaN / Inf in all exported chart arrays
    for row in data["sp500_77y_series"]:
        assert all(
            np.isfinite(row[k])
            for k in ("bh_raw", "tom4_raw", "bh_10v", "tom4_10v", "front_run_10v", "rest_10v", "bh_dd_pct", "tom4_dd_pct")
        )
    for row in data["era3_2006_2026_series"]:
        assert all(np.isfinite(row[k]) for k in ("bh_10v", "tom4_10v", "front_run_10v"))
    for row in data["rolling_sharpe_series"]:
        assert all(np.isfinite(row[k]) for k in ("bh_sharpe", "tom4_sharpe", "front_run_sharpe"))
    for row in data["iwm_duel_series"]:
        assert all(np.isfinite(row[k]) for k in ("bh_raw", "tom4_2bps", "front_run_2bps", "tom4_10v", "front_run_10v"))
    for row in data["rebalance_switch_series"]:
        assert all(np.isfinite(row[k]) for k in ("switch_2bps", "blind_day_m1_2bps"))
    for row in data["tlt_cycle_series"]:
        assert all(np.isfinite(row[k]) for k in ("tlt_cycle_2bps", "tlt_bh"))

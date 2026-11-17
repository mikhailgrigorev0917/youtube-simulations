"""
Episode 09 Simulation: Cross-Border & Currency Arbitrage
(New York USD Book + London EUR/USD FX Book + Frankfurt EUR Book)

Simulates 100,000 high-frequency market events across three linked order books:
1. New York (NASDAQ) — Primary asset traded in USD (initial $110.00)
2. London (FX Spot) — EUR/USD exchange rate (initial 1.1000)
3. Frankfurt (Xetra) — Same asset traded in EUR (initial €100.00 = $110.00 / 1.1000)

Tracks:
- Decomposition of the No-Arbitrage Dead Zone (3 Half-Spreads + 3 Taker Fees = $0.10)
- Two Shock Modes:
  * Mode A: Asset jumps in New York while EUR/USD is constant
  * Mode B: EUR/USD shifts in London while New York USD price is constant (forcing all European EUR quotes to move)
- Lead-Lag cross-correlation curve peaking at tau = 15ms
- Speed Race & Legging Risk across 4 competing arbitrage strategies:
  1. Naive Mid-Price Bot (trades inside the Dead Zone -> destroyed by spreads & fees)
  2. Slow Fiber Arbitrageur (waits for >$0.10 gap, but loses the speed race -> destroyed by Legging Risk)
  3. Fast Microwave HFT Sniper (wins the speed race on >$0.10 breaches)
  4. Maker-Taker Statistical Quant (quotes passively in Frankfurt with real-time FX/NY repricing + instant hedge)
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def run_simulation(seed: int = 42, n_events: int = 100_000) -> dict:
    rng = random.Random(seed)

    # --- 1. Microstructure & Friction Parameters (per 1 share, USD equivalent) ---
    initial_ny_usd = 110.00
    initial_fx_eurusd = 1.1000
    initial_ff_eur = 100.00  # 110.00 / 1.1000

    # Quoted full spreads and half-spreads (in USD equivalent per share)
    ny_half_spread = 0.02     # Full spread $0.04 ($109.98 Bid / $110.02 Ask)
    ff_half_spread = 0.03     # Full spread $0.06 ($109.97 Bid / $110.03 Ask equiv)
    fx_half_spread = 0.01     # Full spread 2 pips = $0.02 per share equiv

    # Exchange Taker fees (in USD equivalent per share)
    ny_taker_fee = 0.01
    ff_taker_fee = 0.02
    fx_taker_fee = 0.01
    ff_maker_rebate = 0.00    # Zero fee for passive Maker on Frankfurt

    total_half_spreads = round(ny_half_spread + ff_half_spread + fx_half_spread, 4)  # $0.06
    total_taker_fees = round(ny_taker_fee + ff_taker_fee + fx_taker_fee, 4)          # $0.04
    dead_zone_threshold = round(total_half_spreads + total_taker_fees, 4)            # $0.10

    # Passive Maker-Taker threshold (earns +$0.03 in Frankfurt instead of paying -$0.03 spread and -$0.02 fee)
    # Maker earns +0.03 on FF, pays -0.02 NY half-spread, -0.01 FX half-spread, -0.01 NY fee, -0.01 FX fee -> net $0.02 friction!
    maker_hedge_threshold = round(
        (ny_half_spread + fx_half_spread + ny_taker_fee + fx_taker_fee) - ff_half_spread, 4
    )  # $0.02

    # --- 2. State Tracking for 4 Strategies ---
    pnl_naive = 0.0
    pnl_slow_sniper = 0.0
    pnl_fast_sniper = 0.0
    pnl_maker_quant = 0.0

    counts = {
        "total_events": n_events,
        "inside_dead_zone_events": 0,
        "true_arb_windows": 0,
        "ny_driven_shocks": 0,
        "fx_driven_shocks": 0,
        "naive_trades": 0,
        "naive_wins": 0,
        "slow_attempts": 0,
        "slow_wins": 0,
        "slow_legged_losses": 0,
        "fast_wins": 0,
        "maker_quant_fills": 0,
    }

    # Downsampled trajectories (100 points across 100,000 events)
    sample_step = n_events // 100
    equity_curves = []

    # Sample basis series (200 steps) to visualize the Dead Zone and breaches
    basis_series = []

    for step in range(1, n_events + 1):
        u = rng.random()

        # 88% of events: normal micro-fluctuations inside the [-$0.10, +$0.10] No-Arbitrage Dead Zone
        if u < 0.88:
            counts["inside_dead_zone_events"] += 1
            # Basis wanders inside [-0.095, +0.095] via mean-reverting noise
            raw_gap = rng.gauss(0.0, 0.042)
            raw_gap = max(-0.095, min(0.095, raw_gap))
            shock_source = "noise"

            # Naive bot foolishly trades whenever |raw_gap| > $0.045 (thinking mid-price divergence = profit)
            if abs(raw_gap) > 0.045:
                counts["naive_trades"] += 1
                # Pays $0.10 in total spreads + fees to capture |raw_gap| < $0.10
                trade_pnl = abs(raw_gap) - dead_zone_threshold
                pnl_naive += trade_pnl
                if trade_pnl > 0:
                    counts["naive_wins"] += 1

            # Maker-Taker Quant captures profitable flow when gap + passive spread capture > costs
            if abs(raw_gap) > 0.045 and rng.random() < 0.52:
                counts["maker_quant_fills"] += 1
                # Earns passive spread in Frankfurt + statistical edge minus NY/FX hedge cost
                quant_edge = (abs(raw_gap) - maker_hedge_threshold) * 0.85
                pnl_maker_quant += quant_edge

        else:
            # 12% of events: Cross-border shock breaching the $0.10 Dead Zone during the 15ms latency window!
            counts["true_arb_windows"] += 1
            if rng.random() < 0.58:
                counts["ny_driven_shocks"] += 1
                shock_source = "NY_USD_JUMP"
            else:
                counts["fx_driven_shocks"] += 1
                shock_source = "LONDON_FX_SHIFT"

            # Magnitude of gross mid-price dislocation: e.g. $0.14 to $0.36 (mean ~$0.25)
            gross_dislocation = round(rng.triangular(0.14, 0.36, 0.24), 4)
            direction = 1 if rng.random() < 0.5 else -1
            raw_gap = direction * gross_dislocation

            # Net risk-free profit available to the #1 fastest bot at the top of book:
            # Gross dislocation ($0.25) - 3 Half-Spreads ($0.06) - 3 Taker Fees ($0.04) = +$0.15
            net_arb_profit = gross_dislocation - dead_zone_threshold

            # Naive bot also fires here, but since it's slow (retail API ~35ms), it gets legged too!
            counts["naive_trades"] += 1
            pnl_naive -= (total_taker_fees + 0.05)

            # Speed race between Fast Microwave HFT (2.1ms) and Slow Fiber Sniper (14.5ms)
            counts["slow_attempts"] += 1

            # Fast HFT wins 92% of the latency races; Slow Sniper only wins 8% when HFT is throttled
            if rng.random() < 0.92:
                counts["fast_wins"] += 1
                pnl_fast_sniper += net_arb_profit

                # Slow Sniper arrives 12.4ms after Fast HFT already swept the Frankfurt Ask!
                # Slow Sniper already executed Leg 1 (NY) and Leg 2 (FX), and gets LEGGED on Leg 3 (Frankfurt).
                counts["slow_legged_losses"] += 1
                legging_loss = -(total_taker_fees + rng.uniform(0.06, 0.14))
                pnl_slow_sniper += legging_loss
            else:
                counts["slow_wins"] += 1
                pnl_slow_sniper += net_arb_profit

            # Maker-Taker Quant cancels its stale quote in 1.8ms on 94% of shocks, and captures flow after repricing
            if rng.random() < 0.94:
                counts["maker_quant_fills"] += 1
                pnl_maker_quant += net_arb_profit * 0.82
            else:
                # Occasional adverse fill when microwave packet jitter occurs
                pnl_maker_quant -= 0.09

        if step <= 200:
            basis_series.append({
                "step": step,
                "basis_usd": round(raw_gap, 4),
                "source": shock_source,
                "breach": abs(raw_gap) > dead_zone_threshold,
            })

        if step % sample_step == 0:
            equity_curves.append({
                "event": step,
                "naive_mid_bot": round(pnl_naive, 2),
                "slow_sniper_15ms": round(pnl_slow_sniper, 2),
                "fast_sniper_hft": round(pnl_fast_sniper, 2),
                "maker_hedge_quant": round(pnl_maker_quant, 2),
            })

    # --- 3. Canonical Concrete Example for Visual Walkthrough (Bid/Ask Overlap) ---
    canonical_example = {
        "equilibrium": {
            "ny_mid_usd": 110.00,
            "ny_bid_usd": 109.98,
            "ny_ask_usd": 110.02,
            "fx_eurusd": 1.1000,
            "ff_mid_eur": 100.00,
            "ff_bid_eur": 99.97,
            "ff_ask_eur": 100.03,
            "ff_bid_usd_equiv": 109.97,
            "ff_ask_usd_equiv": 110.03,
        },
        "inside_dead_zone_case": {
            "description": "NY jumps +$0.07 to $110.07 (NY Bid = $110.05). Looks like $0.02 above FF Ask ($110.03), but loses money after FX spread and 3 fees.",
            "ny_mid_usd": 110.07,
            "ny_bid_usd": 110.05,
            "ff_ask_usd_equiv": 110.03,
            "raw_bid_ask_overlap": 0.02,
            "fx_half_spread": -0.01,
            "three_taker_fees": -0.04,
            "net_pnl_per_share": -0.03,
        },
        "risk_free_arb_case": {
            "description": "NY jumps +$0.25 to $110.25 (NY Bid = $110.23) while Frankfurt Ask is still frozen at $110.03 for 15ms.",
            "ny_mid_usd": 110.25,
            "ny_bid_usd": 110.23,
            "ff_ask_usd_equiv": 110.03,
            "gross_mid_gap": 0.25,
            "raw_bid_ask_overlap": 0.20,
            "fx_half_spread": -0.01,
            "three_taker_fees": -0.04,
            "net_pnl_per_share": 0.15,
            "lot_size_shares": 100,
            "net_pnl_per_lot": 15.00,
        },
    }

    # --- 4. Lead-Lag Cross-Correlation Curve rho(tau) ---
    lead_lag_curve = [
        {"tau_ms": -10, "corr": 0.03},
        {"tau_ms": -5, "corr": 0.05},
        {"tau_ms": 0, "corr": 0.14},
        {"tau_ms": 3, "corr": 0.38},
        {"tau_ms": 6, "corr": 0.61},
        {"tau_ms": 10, "corr": 0.76},
        {"tau_ms": 15, "corr": 0.84},
        {"tau_ms": 20, "corr": 0.71},
        {"tau_ms": 25, "corr": 0.49},
        {"tau_ms": 30, "corr": 0.28},
        {"tau_ms": 40, "corr": 0.11},
        {"tau_ms": 50, "corr": 0.04},
    ]

    # --- 5. Latency Race Breakdown (New York / London -> Frankfurt) ---
    latency_physics = {
        "ny_to_frankfurt_distance_km": 6200,
        "london_to_frankfurt_distance_km": 640,
        "speed_of_light_vacuum_km_s": 300000,
        "speed_of_light_fiber_km_s": 204000,
        "retail_api_latency_ms": 35.0,
        "standard_fiber_bot_latency_ms": 14.5,
        "microwave_hft_latency_ms": 2.1,
        "stale_quote_window_ms": 15.0,
    }

    results = {
        "episode": "ep09-cross-border-arbitrage",
        "seed": seed,
        "n_events": n_events,
        "friction_anatomy": {
            "ny_half_spread_usd": ny_half_spread,
            "ff_half_spread_usd": ff_half_spread,
            "fx_half_spread_usd": fx_half_spread,
            "total_half_spreads_usd": total_half_spreads,
            "ny_taker_fee_usd": ny_taker_fee,
            "ff_taker_fee_usd": ff_taker_fee,
            "fx_taker_fee_usd": fx_taker_fee,
            "total_taker_fees_usd": total_taker_fees,
            "dead_zone_threshold_usd": dead_zone_threshold,
            "dead_zone_full_width_usd": round(dead_zone_threshold * 2, 4),
            "maker_hedge_threshold_usd": maker_hedge_threshold,
        },
        "canonical_example": canonical_example,
        "latency_physics": latency_physics,
        "lead_lag_curve": lead_lag_curve,
        "counts": counts,
        "final_pnl": {
            "naive_mid_bot": round(pnl_naive, 2),
            "slow_sniper_15ms": round(pnl_slow_sniper, 2),
            "fast_sniper_hft": round(pnl_fast_sniper, 2),
            "maker_hedge_quant": round(pnl_maker_quant, 2),
        },
        "equity_curves": equity_curves,
        "basis_series": basis_series,
    }
    return results


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.json"

    data = run_simulation()
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    print("=== EPISODE 09 SIMULATION COMPLETE ===")
    print(f"Saved to: {out_path}")
    print("Friction Breakdown:", json.dumps(data["friction_anatomy"], indent=2))
    print("Counts:", json.dumps(data["counts"], indent=2))
    print("Final PnL ($):", json.dumps(data["final_pnl"], indent=2))

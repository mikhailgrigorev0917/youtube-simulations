#!/usr/bin/env python3
"""
Episode 09: Cross-Border & Currency Arbitrage Microstructure Simulation Runner.
"""

import argparse
import sys

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from simulation.game import run_simulation


def main():
    parser = argparse.ArgumentParser(description="Cross-Border Arbitrage & Legging Risk Simulator")
    parser.add_argument("--events", type=int, default=100000, help="Number of market events")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    print(f"🌐 Running {args.events:,} cross-border arbitrage events (NY + London FX + Frankfurt)...", flush=True)
    res = run_simulation(seed=args.seed, n_events=args.events)
    pnl = res["final_pnl"]
    fa = res["friction_anatomy"]

    print("\n" + "=" * 65)
    print("📊 EPISODE 09 SIMULATION RESULTS")
    print("=" * 65)
    print(f"No-Arbitrage Dead Zone: ±${fa['dead_zone_threshold_usd']:.2f} (${fa['dead_zone_full_width_usd']:.2f} total width)")
    print(f"   • Naive Mid-Price Bot:      ${pnl['naive_mid_bot']:+,.2f}")
    print(f"   • Slow Fiber Sniper (15ms): ${pnl['slow_sniper_15ms']:+,.2f}")
    print(f"   • Fast Microwave HFT:       ${pnl['fast_sniper_hft']:+,.2f}")
    print(f"   • Maker-Taker Quant:        ${pnl['maker_hedge_quant']:+,.2f}")
    print("=" * 65)


if __name__ == "__main__":
    main()

# Episode 27: `ep27-subway-cascade`

**Working Title:** *I Closed One NYC Subway Switch. 4 Hours Later...*  
**Domain:** `real_life_systems` / `everyday_math`  
**Format:** Polish Track (6-Role, 3-Gate) | **Short Rotation:** `A_interactive_bet` (Format A)  
**Blueprint Reference:** Brute Force Lab (`4CpZ2doUbWM`, 694K views / 225.5× subs — `ADOPT`: `1 Story Run → 4,000 Monte Carlo → Sensitivity Tests → Check My Work`)

## Premise & Real-World Anchor
The **DeKalb Avenue Interlocking** in Downtown Brooklyn is the most notorious at-grade bottleneck in the New York City Subway (`B`, `D`, `N`, `Q`, `R` trains, 18 switches, 1,600+ daily trains, 1915 flat interlocking). During the AM rush hour, closing just **one crossover switch for 15 minutes** (08:00–08:15 AM) triggers a nonlinear dwell-time and fixed-block backpressure cascade that spills across **3 boroughs** (Brooklyn, Manhattan, Queens) for hours after the switch reopens.

## Core Experiments
1. **Zero-Jam Sanity Baseline (`jam_minutes = 0`)**: Confirms stable rush-hour headway flow.
2. **Hero Story Run (`08:00–12:00`, 241 minute points)**: Single 15-min switch jam at DeKalb and its 4-hour ghost wave.
3. **Utilization Phase-Transition Sweep (`ρ ∈ [0.40, 0.96]`, 121 points)**: Nonlinear recovery explosion past critical utilization.
4. **4,000-Run Monte Carlo Ensemble**: Randomized rush-hour mornings quantifying per-borough/station spillover risk and recovery percentiles.
5. **Paired 4-Regime Engineering Showdown**: `baseline_interlined` vs `cbtc_only` vs `deinterlined_weld_switch` (honestly accounting for displaced one-seat rider transfer penalties) vs `cbtc_plus_deinterlined`.
6. **Check-My-Work Sensitivity Tests**: `10m`, `15m`, `30m` outage durations and emergency express-bypass mitigation.

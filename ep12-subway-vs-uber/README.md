# Episode 12: The Hidden Math of NYC Transit — Why a 6-Minute Train Makes You Wait 7 (`ep12-subway-vs-uber`)

**YouTube Video:** Scheduled (Dec 4, 2026)

Quantitative simulation analyzing **1,142,883,091 NYC TLC trip records** paired with **MTA GTFS headway telemetry** and a **50,000-commute Monte Carlo transit engine** (`simulation/sim.py`).

## Six Mathematical Paradoxes Covered (`data/results.json`)

1. **Feller's Inspection Paradox & Train Bunching:** With a `6.0`-minute scheduled headway and bunching dispersion (`CV^2 = 1.424`), uniform commuter arrivals yield an expected wait of **`7.27` minutes** (`32.8%` wait over 10 minutes).
2. **Uber's "3 Minutes Away" Selection Bias & 1-Way Grid Loops:** Euclidean pre-booking previews (`2.9m` median) ignore Manhattan's `0.85`-mile 4-turn one-way loops and `38.2%` driver ping-rejection rate, pushing actual median pickup to **`7.3` minutes** (`11.9m` 90th percentile).
3. **The 2-Transfer Tail-Risk Inversion (Mean vs. `P95`):** On 2-transfer routes, subway still beats Uber on mean (`28.5m` vs `34.2m`) yet loses in the 95th-percentile tail (**`51.9m` vs `43.5m`**).
4. **The 42.1% Empty-Car Swarm & BPR 4th-Power Cliff:** Scaling active fleets from `20,000` to `85,000` cuts pickup wait by `2.8m`, while `42.1%` empty cruising pushes $V/C > 0.78$, adding `+24.0m` drive time (`+21.2m` net slowdown).
5. **Inverse Braess's Paradox & 4:15 PM Shift Vacuum:** Closing Broadway shortcuts lifted avenue speeds **`+16.3%`** (`4.3 -> 5.0 MPH`), while synchronized `16:00–16:45` shift handoffs slash active supply by `27.3%`.
6. **Decreasing Hazard-Rate Platform Trap:** Expected remaining wait drops from `6.2m` at $t=0$ to `4.4m` at $t=4\text{m}$, then inflects upward to **`7.9m`** at $t=8\text{m}$ and **`11.6m`** at $t=10\text{m}$.

## Quick Start

```bash
# Run deterministic Monte Carlo & renewal-theory simulation
python simulation/sim.py

# Verify mathematical invariants
pytest simulation/tests/test_simulation.py -v
```

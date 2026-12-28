# Episode 19: The Hidden Math of Flight Delays (`ep19-flight-delays`)

**Title:** *Why a "15-Minute" Flight Delay Turns Into 2 Hours (7 Million Flights Analyzed)*

## Key Verified Findings (`data/results.json`)
- **Dataset Scope:** All `7,079,061` U.S. DOT BTS domestic flights in 2024 (`6,965,247` operated, `96,315` cancelled / `1.36%`) + historical July benchmarks (`2000`, `2005`, `2015`, `2024`).
- **Weather Myth (`103,794,713` delay minutes):** `LateAircraftDelay` = **`40.44%`**, `CarrierDelay` = **`34.51%`**, `NASDelay` = `18.90%`, `WeatherDelay` = **`5.97%`**.
- **Domino Cascade & 8 PM Cliff:** `6:00 AM` = **`9.58%`** late (`-2.18m` mean arr delay) vs `8:00 PM` = **`30.44%`** late (`+15.47m` mean arr delay). A `60–120m` Leg 1 delay leaves **`140.5m`** of downstream delay across the aircraft's day.
- **60-Minute Gate Trap (`2.90M` delayed departures):** Remaining wait rises strictly with time already waited: `t=0 -> 38.2m`, `t=15 -> 57.2m`, `t=60 -> 86.1m` (`40.3%` wait ≥60m more), `t=180 -> 157.1m`.
- **Schedule Padding (`2000 -> 2024`):** Median buffer grew from `2.0m` (`42.6%` early) in July 2000 to `7.0m` (`62.0%` early) across 2024; **`19.48%`** of departures ≥15m late still arrive `<15m` late.
- **50,000-Trip Tournament:** `Data-Driven Flyer` (`06:00–07:59`, `90m` layover, `60m` rebook) achieves **`80.47%`** on-time, **`2.72%`** disrupted (`24.1m` mean, `129.0m` P95) vs `Evening Tight-Connector` (`62.95%` on-time, `20.94%` disrupted, `100.2m` mean, `458.0m` P95).

## Directory Layout
- `simulation/download_bts.py` — Official BTS ZIP downloader (2024 full year + July 2000/2005/2015).
- `simulation/explore_bts.py` — Full EDA producing `data/eda_summary.json`.
- `simulation/sim.py` — Generates 151-pt smooth curves & 50,000-trip empirical tournament (`data/results.json`).
- `simulation/build_scenes.py` — Generates Remotion scene specs (`scenes/*.json`).
- `simulation/tests/test_sim.py` — `pytest` verification suite.
- `script.md`, `voiceover.json`, `narrative_review.md`, `visual_manifest.md`, `youtube_metadata.md`, `shorts.md`.

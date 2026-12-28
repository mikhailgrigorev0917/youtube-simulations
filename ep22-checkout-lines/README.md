# Episode 22: Supermarket Checkout Lines (`ep22-checkout-lines`)

## Concept & Audience Goal
- **Domain:** `real_life_systems` (Everyday math & queueing theory — universally relatable topic designed for high subscriber conversion, like rate, and comment velocity).
- **Working Angle:** Why supermarket checkout lines feel rigged, why the "other line" really does move faster, whether Express Lanes and Item-Counting actually help, and why **Self-Checkout** collapses during rush hour due to the **Hidden 1-Attendant Bottleneck**.
- **Strict English-Only Channel Rule:** All scripts, voiceover, visuals, metadata, and Shorts are strictly in English.

## Core Hypotheses to Test via Real-Parameter Discrete-Event Simulation
1. **Baseline Setup:** 6-lane supermarket checkout bank, 100,000+ simulated shoppers (across paired rush-hour & moderate-traffic days), calibrated to empirical retail data:
   - **Basket-size distribution:** Realistic bimodal/log-normal retail distribution (quick-trip shoppers with 3–12 items vs weekly-cart shoppers with 25–75 items; e.g., Instacart / retail checkout studies).
   - **Human Cashier Service Model:** Real trained cashier scan speed (~24 items/min = 2.5s/item) + fixed transaction/payment overhead (~30s mean with variance for bagging/card/cash/price checks).
   - **Self-Checkout (SCO) Service Model:** Real consumer scan speed (~10–12 items/min = 5.0–6.0s/item) + payment overhead (~25s) + **ECR Retail Loss Group empirical intervention rate (15–20%)** requiring **1 shared human attendant** (mean resolution ~25–35s).
2. **Policies & Architectures to Benchmark (Apples-to-Apples Paired Arrivals):**
   - `multi_shortest_people`: 6 independent lanes, shopper picks shortest queue by headcount.
   - `multi_fewest_items`: 6 independent lanes, shopper counts items in visible carts and picks lowest estimated work.
   - `multi_jockeying`: 6 independent lanes, shopper switches to an adjacent lane if it becomes strictly shorter.
   - `serpentine_single`: 1 shared serpentine queue feeding all 6 cashiers (Trader Joe's / Whole Foods model).
   - `express_lane_10`: 1 dedicated "10 items or fewer" lane + 5 regular independent lanes (test both average wait, small-basket wait, and large-basket tail wait).
   - `self_checkout_6kiosk`: 2 cashiers replaced by 6 self-checkout kiosks (1 serpentine SCO queue + 1 shared attendant) vs equivalent labor (2 human cashiers, or 4 cashiers + 6 SCO vs 6 cashiers) across utilization levels ($\rho = 0.50 \to 0.92$).
3. **Neighbor-Lane Illusion & Inspection Paradox:**
   - Measure exact probability that at least one adjacent lane (left or right) finishes before your lane in `multi_shortest_people`.
   - Measure duration-weighted "stuck behind a mega-cart" exposure vs unweighted cart frequency.
4. **Midpoint Twist (Second Hook):**
   - Self-Checkout looks faster at moderate traffic (6 kiosks > 2 cashiers), **until** rush hour + the 18% intervention rate turns the single human attendant into a hidden single-server bottleneck that locks 3–4 kiosks at once and explodes tail waits!
5. **Clean Micro-Example (Primer Principle):**
   - Extract 1 exact, clean rush-hour arrival trace (e.g., 1 shopper arriving at minute 12 with 8 items) showing step-by-step how they fare in `multi_shortest_people` vs `multi_fewest_items` vs `serpentine_single` vs `self_checkout_6kiosk` during an attendant lockup.

## Pipeline Architecture
- **Mode:** `polish_track` (6-Role + 3-Gate Architecture: `Gate A`, `Gate B1`, `Gate B2`).
- **Upgrades from `ep21` Retro (`docs/PIPELINE_RETRO_LOG.md`):**
  - Clamp easing domain inputs `[0, 1]` inside shared Remotion easing utilities.
  - Right-edge SVG bounds protection (`textAnchor="end"` / dynamic flip).
  - Pre-flight YouTube OAuth check before `daily-sync`; `image-generator` 503 fallback to procedural Remotion 3D-styled hero art if needed.
  - Capture `generation_metadata.json` at Stage 2 and Stage 6.

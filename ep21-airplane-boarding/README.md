# Episode 21: Why Airlines Board Planes the Slowest Way Possible (`ep21-airplane-boarding`)

## Concept & Core Paradox
- **Domain:** Everyday Physical Systems / Queueing Theory & Cellular Automata (following the high-retention template of `ep12-subway-vs-uber`, `ep19-flight-delays`, and `ep20-elevators`).
- **Cabin Model:** Single-aisle narrow-body aircraft (Airbus A320 / Boeing 737-800 — 30 rows × 6 seats `A B C | D E F` = 180 passengers).
- **Core Questions to Test Empirically:**
  1. Why is intuitive **Back-to-Front (zone)** boarding slower than **pure Random** boarding?
  2. How fast are **WilMA (Window-Middle-Aisle)**, **Reverse Pyramid**, and **Steffen Optimal** under calibrated empirical walking, luggage-stowage, and seat-interference distributions?
  3. **Midpoint Re-Hook (Real-World Stress Test):** Why don't airlines actually use Steffen? What happens to Steffen, WilMA, Random, and Back-to-Front when you add **traveling families/groups (20–40%)**, **overhead bin saturation / high carry-on load**, **late/non-compliant passengers**, and **Priority Boarding monetization**?
- **Visual Hook:** Live 2D top-down cabin cellular automaton (180 glowing passenger agents moving down the aisle, stowing bags, triggering seat-interference swaps, and forming red traffic jams).

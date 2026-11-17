# Episode 09: Cross-Border & Currency Arbitrage Simulation

A 100,000-event simulation across three linked order books (New York NASDAQ USD, London FX EUR/USD, Frankfurt Xetra EUR) proving why "risk-free" arbitrage bankrupts 99% of bots through the No-Arbitrage Dead Zone and Legging Risk.

[Watch the full video on YouTube](https://youtu.be/EyQwhJJ6V1w)

## Key Microstructure Findings

1. **The 10¢ No-Arbitrage Dead Zone:** 3 half-spreads (`6¢`) + 3 exchange taker fees (`4¢`) create a `±$0.10` friction tunnel where `87.9%` of market moves are un-arbitrageable.
2. **The 15ms Transatlantic Lag:** Undersea fiber slows light by 32% (`204,000 km/s`), creating a `ρ = 0.84` lead-lag window before microwave HFTs (`2.1ms`) sweep stale quotes.
3. **Legging Risk:** Arriving 2nd in the speed race fills Leg 1 & Leg 2 while Leg 3 vanishes — turning a `+15¢` theoretical profit into an emergency `-9¢/share` loss.

## Quickstart

```bash
cd ep09-cross-border-arbitrage
pytest simulation/tests
python run_simulation.py --events 100000
```

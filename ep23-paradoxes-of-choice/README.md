# Episode 22: Every Paradox of Choice, Simulated (100,000 Agents)

An empirical, simulation-first response to classic game-theory & decision-science paradoxes. Rather than stopping at textbook thought experiments, we simulate all 10 paradoxes across **100,000 trials each** in Python (`NumPy`, deterministic seed `20261222`) to expose the exact phase transitions where textbook rationality wins — and where real-world noise, utility, or adversaries shatter it.

## Key Verified Results (`data/results.json`)

| # | Paradox | Textbook Claim | Verified Simulation Finding (`100,000` trials) |
|---|---|---|---|
| 1 | **Jam Paradox** | More options = fewer purchases | High-friction overload drops `36.86%` (`N=6`) → `14.04%` (`N=24`); Clear preferences climb `53.82%` → `99.80%` (`N=50`). |
| 2 | **The Truel** | Weakest shooter wins most by missing | Ground shot: Weak `39.74%`, Medium `38.06%`, Sniper `22.20%`. Banning intentional miss drops Weak to `31.03%` and rockets Medium to `54.02%`. |
| 3 | **Five Pirates** | Captain keeps `98` (`98-0-1-0-1`) | At `10%` trembling-hand spite noise, greedy `98` survives `81.06%` (`79.44` EV gold) vs. insurance `96-0-1-2-1` surviving `97.21%` (`93.32` EV gold). |
| 4 | **Traveler's Dilemma** | Nash equilibrium collapses to `\$2` | Evolutionary replicator dynamics (500 gen): at bonus `R=\$2`, mean stabilizes at `\$93.68`; at `R=\$25`, collapses straight to `\$2.05`. |
| 5 | **Winner's Curse** | Winner overpays in common-value auctions | True value `\$100` (`σ=\$20`): `N=2` loses `-\$11.27`; `N=50` bids `\$144.99` and loses `-\$44.99` on average. |
| 6 | **Centipede Game** | Backward induction ends on Move 1 (`\$4`) | Injecting just `5%` cooperators shifts selfish best-response to Move `10` and boosts average payout `26×` to `\$105.36`. |
| 7 | **Condorcet Cycle** | Pairwise majority can loop | `101`-voter random elections: cycles occur `8.54%` (3 candidates), `25.20%` (5 candidates), `36.59%` (7 candidates); Agenda Setter has `100%` control. |
| 8 | **Allais Paradox** | Picking A & D violates Expected Utility | Under CRRA (`ρ=1.5`) + Kahneman-Tversky certainty weighting (`γ=0.61`), `\$50K` net worth picks **A+D**; flips to **B+D** at `\$500K+`. |
| 9 | **Ellsberg Paradox** | Avoiding unknown urns is irrational | Known `50/50` EV = `\$50.11`; Nature Unknown = `\$49.78`; Adversarial (`60%`) collapses to `\$20.09` (`\$0.00` at `100%`). |
| 10 | **Newcomb's Problem** | One box vs. Two boxes splits thinkers | Analytical crossover at `50.05%` accuracy. At `51%`, One-Box leads by `+\$20,040` (`\$510,330` vs `\$490,290`); at `99%`, `\$989,150` vs `\$11,250`. |

## Reproducing the Data

```bash
python episodes/ep22-paradoxes-of-choice/simulation/run_all.py
pytest episodes/ep22-paradoxes-of-choice/simulation/tests/test_paradoxes.py -v
```

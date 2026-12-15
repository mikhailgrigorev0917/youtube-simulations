# Game Theory & Monte Carlo Simulations

Open-source simulation engines, evolutionary bot tournaments, and empirical datasets accompanying the YouTube quantitative game theory channel.

## Episodes

| Episode | Topic | Simulated Games | Folder | YouTube Video |
|:---:|---|:---:|:---:|:---:|
| **Ep 01** | **Battleship:** Evolutionary Strategy Tournament, Parity & Bayesian Heatmaps | `10,000,000` | [`ep01-battleship/`](./ep01-battleship/) | [Watch](https://youtu.be/hSvY6mUC5_o) |
| **Ep 02** | **UNO:** The Math of Betrayal, Color Flow & Bayesian Card Counting | `1,000,000` | [`ep02-uno/`](./ep02-uno/) | [Watch](https://youtu.be/KTxqQCnhxUQ) |
| **Ep 03** | **Catan:** 47,000 Human Matches & 500,000 Multi-Agent Simulations | `500,000` | [`ep03-catan/`](./ep03-catan/) | [Watch](https://youtu.be/SbwhiAGGUuw) |
| **Ep 04** | **2048:** The 2014 Corner Lie, Parity Poisoning & Expectimax AI | `5,800` | [`ep04-2048/`](./ep04-2048/) | [Watch](https://youtu.be/VLQegGMLVSA) |
| **Ep 05** | **Scrabble:** 2M Turns, The 6-Tile Trap & Rack Leave AI | `2,005,498` | [`ep05-scrabble/`](./ep05-scrabble/) | [Watch](https://youtu.be/Ro8JRJaJnQo) |
| **Ep 06** | **Monopoly:** The 32-House Chokehold & Markov Absorption | `50,000` | [`ep06-monopoly/`](./ep06-monopoly/) | [Watch](https://youtu.be/ucVBjFOFMOU) |
| **Ep 07** | **Limit Order Book:** Microstructure, FIFO Priority & Slippage Math | `L2 Binance` | [`ep07-limit-order-book/`](./ep07-limit-order-book/) | [Watch](https://youtu.be/B4aalVt3ZkE) |
| **Ep 08** | **Market Making:** Adverse Selection, Winner's Curse & Toxic Flow | `100,000` | [`ep08-market-making/`](./ep08-market-making/) | [Watch](https://youtu.be/nIxISlYutcg) |
| **Ep 09** | **Cross-Border Arbitrage:** Dead Zones, 15ms Lag & Legging Risk | `100,000` | [`ep09-cross-border-arbitrage/`](./ep09-cross-border-arbitrage/) | [Watch](https://youtu.be/EyQwhJJ6V1w) |
| **Ep 10** | **The Volatility Tax:** Ergodicity Breaking & Kelly Cliff | `100,000` | [`ep10-volatility-tax/`](./ep10-volatility-tax/) | [Watch](https://youtu.be/2ajNr3-omPQ) |
| **Ep 11** | **The Backtest Mirage:** 1,000 Monkeys & Deflated Sharpe | `1,000 bots × 1k` | [`ep11-backtest-mirage/`](./ep11-backtest-mirage/) | [Watch](https://youtu.be/GTpgErKqjBk) |
| **Ep 12** | **NYC Transit Math:** Inspection Paradox, Tails & BPR Cliff | `50,000 + 1.1B TLC` | [`ep12-subway-vs-uber/`](./ep12-subway-vs-uber/) | Scheduled (Dec 4) |
| **Ep 13** | **The Sleeping Trader:** 33-Year Overnight SPY Anomaly | `8,511 days × 11` | [`ep13-overnight-anomaly/`](./ep13-overnight-anomaly/) | [Watch](https://youtu.be/gBPOOWuHyC0) |
| **Ep 14** | **The Broken Pair:** KO vs PEP StatArb, Baskets & 1m Mirage | `11,566 days + 1m/5m` | [`ep14-stat-arb-ko-pep/`](./ep14-stat-arb-ko-pep/) | [Watch](https://youtu.be/1a3a2Vp24iI) |
| **Ep 21** | **Airplane Boarding Math:** A320 Queueing, Carry-On Explosion & Rule-Breaker Paradox | `3,000 flights × 6` | [`ep21-airplane-boarding/`](./ep21-airplane-boarding/) | Scheduled (Dec 22) |

---

## Quickstarts

### Episode 01 — Battleship Evolutionary Tournament
```bash
cd ep01-battleship
pytest simulation/tests
python run_tournament.py --games 1000 --no-plot --no-replays
```

### Episode 02 — UNO Simulator
```bash
cd ep02-uno
pytest simulation/tests/test_uno.py
python simulation/run_uno.py --games 10000
```

### Episode 03 — Catan Multi-Agent Tournament
```bash
cd ep03-catan
pytest simulation/tests
python run_tournament.py --games 500 --workers 8
```

### Episode 04 — 2048 Expectimax AI & Tournament
```bash
cd ep04-2048
pytest simulation/tests
python run_tournament.py --games 50
python run_tournament.py --bot expectimax --games 20 --depth 3
```

### Episode 05 — Scrabble 5-Bot Tournament
```bash
cd ep05-scrabble
pytest simulation/tests
python run_tournament.py --games 50
```

### Episode 06 — Monopoly Markov Solver & Tournament
```bash
cd ep06-monopoly
python run_tournament.py --markov-only
python run_tournament.py --games 1000
```

### Episode 07 — Limit Order Book L2 Slippage Analyzer
```bash
cd ep07-limit-order-book
python analyze_orderbook.py
```

### Episode 08 — Market Making Adverse Selection Simulator
```bash
cd ep08-market-making
python run_simulation.py --events 100000
```

### Episode 09 — Cross-Border Arbitrage & Legging Risk Simulator
```bash
cd ep09-cross-border-arbitrage
pytest simulation/tests
python run_simulation.py --events 100000
```

### Episode 10 — The Volatility Tax & Kelly Criterion
```bash
cd ep10-volatility-tax
python simulation/sim.py
```

### Episode 11 — The Backtest Mirage & Deflated Sharpe
```bash
cd ep11-backtest-mirage
pytest simulation/tests/test_simulation.py -v
python simulation/sim.py
```

### Episode 12 — NYC Transit Math (Subway vs. Uber)
```bash
cd ep12-subway-vs-uber
pytest simulation/tests/test_simulation.py -v
python simulation/sim.py
```

### Episode 13 — The Sleeping Trader (Overnight Anomaly)
```bash
cd ep13-overnight-anomaly
python simulation/fetch_data.py
python simulation/backtest.py
```

### Episode 14 — The Broken Pair (KO vs. PEP Statistical Arbitrage)
```bash
cd ep14-stat-arb-ko-pep
python simulation/fetch_data.py
python simulation/backtest.py
pytest simulation/tests/test_stat_arb.py -v
```

### Episode 21 — Why Airplane Boarding Is Mathematically Broken (Airbus A320)
```bash
cd ep21-airplane-boarding
pytest simulation/tests/test_boarding.py -v
python simulation/run_experiments.py
```

---

## License

MIT License — feel free to fork, test your own custom strategies, and submit pull requests!

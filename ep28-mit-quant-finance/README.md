# Episode 30 — MIT 18.S096 Quant Finance Simulated

Self-contained quantitative compression of **MIT 18.S096** (*Topics in Mathematics with Applications in Finance*) across three deterministic Python simulations (`seed=42`):

1. **Module 1 (L1, L3, L5, L7, L9):** Gaussian GBM vs. Jump-Diffusion + Volatility Clustering (`99%` VaR breaches, Expected Shortfall, `3x`-leveraged \$1,000,000 fund ruin rate).
2. **Module 2 (L2, L14–L16):** 6-asset Markowitz Efficient Frontier (`5,000` random portfolios) and crisis correlation-to-`0.88` collapse (Max Sharpe vs. Equal-Weight vs. Risk Parity).
3. **Module 3 (L17–L20):** Itô's Lemma volatility drag (`mu = 0%`, `sigma = 10%, 25%, 50%`) and Black-Scholes daily dynamic delta hedging on Bull (`+40%`) vs. Bear (`-20%`) stocks, plus `10 bps` transaction cost friction.

## Run Simulations & Tests

```powershell
python episodes/ep28-mit-quant-finance/simulation/run_all.py
pytest episodes/ep28-mit-quant-finance/simulation/tests -v
```

Output ground truth: `episodes/ep28-mit-quant-finance/data/results.json`.

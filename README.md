# Monte Carlo Portfolio Risk

Estimates how much a portfolio could lose over the next few days, using three
simulation models, then backtests each model to see whether its estimates hold up.

| Model | Fat tails | Assets crash together | Reacts to current volatility |
|---|---|---|---|
| Multivariate normal | no | no | no |
| Multivariate Student-t (df by maximum likelihood) | yes | yes | no |
| Filtered historical simulation (EWMA volatility) | yes | yes | yes |

**Outputs:** Value at Risk, Expected Shortfall, simulation standard errors, and each
asset's contribution to Expected Shortfall.

**Backtest:** rolling one-day forecasts using only past data, checked with the Kupiec
test (right number of breaches?) and the Christoffersen test (are breaches independent?).

## Run it

```bash
pip install -r requirements.txt
python -m mcrisk --demo                                          # simulated prices
python -m mcrisk --tickers SPY TLT GLD --weights 0.6 0.3 0.1     # Yahoo Finance
python -m mcrisk --csv prices.csv --level 0.975 --horizon 5
python -m pytest
```

Tables and charts are written to `results/`. All options: `python -m mcrisk --help`.

## Results: 60% SPY, 30% TLT, 10% GLD

One-day 99% VaR, 2,516 trading days, data to 31 December 2026.

| Model | Breaches (25 expected) | Kupiec p | Independence p |
|---|---|---|---|
| Normal | 50 | <0.001 | <0.001 |
| Student-t | 39 | 0.010 | <0.001 |
| FHS | 28 | 0.576 | 0.003 |

Only FHS had a breach count consistent with 99% VaR. It still failed the
independence test: three pairs of breaches fell on consecutive trading days
(February 2018, February 2020, April 2025). EWMA volatility reacts only
after the first shock.

![Loss tail](images/tail.png)
![Backtest](images/backtest.png)


## Assumptions and limits

- Zero drift: over short horizons it is small and its estimate is mostly noise.
- Buy and hold over the horizon; no trading costs or liquidity effects.
- Normal and Student-t weight every day in the window equally, so they adapt slowly.
- The backtest covers one-day forecasts for one portfolio, not the 10-day horizon.
- At 99%, breaches are rare, so the tests have low power.
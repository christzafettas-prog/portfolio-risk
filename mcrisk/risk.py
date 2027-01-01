"""Risk measures. Losses are positive numbers, as a fraction of portfolio value."""
import numpy as np


def asset_losses(sim_log_returns, weights):
    """Loss contributed by each asset (buy and hold). Rows sum to portfolio loss."""
    return -weights * np.expm1(sim_log_returns)


def var_es(losses, level=0.99):
    """Value at Risk, and Expected Shortfall: the mean loss at or beyond VaR."""
    var = np.quantile(losses, level)
    return var, losses[losses >= var].mean()


def component_es(contributions, level=0.99):
    """Each asset's share of ES: its average loss in the portfolio's worst cases."""
    total = contributions.sum(axis=1)
    return contributions[total >= np.quantile(total, level)].mean(axis=0)


def mc_error(losses, level=0.99, batches=20):
    """Standard error of (VaR, ES) from simulation noise, by splitting into batches."""
    est = np.array([var_es(b, level) for b in np.array_split(losses, batches)])
    return est.std(axis=0, ddof=1) / np.sqrt(batches)

"""Rolling one-day-ahead backtest and the standard coverage tests."""
import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import chi2

from .models import MODELS, fit_t_df
from .risk import asset_losses, var_es


def rolling_backtest(returns, weights, level=0.99, window=500, n_sims=10_000,
                     refit_every=20, seed=0):
    """Forecast day t using only the `window` days before t, then compare."""
    x = returns.to_numpy()
    if len(x) <= window:
        raise ValueError(f"Need more than {window} returns to backtest, got {len(x)}")
    rng = np.random.default_rng(seed)
    rows, df = [], None
    for i, t in enumerate(range(window, len(x))):
        past = x[t - window:t]
        if i % refit_every == 0:
            df = fit_t_df(past)
        row = {"loss": asset_losses(x[t], weights).sum()}
        for name, simulate in MODELS.items():
            extra = {"df": df} if name == "Student-t" else {}
            sim = simulate(past, 1, n_sims, rng, **extra)
            row[f"{name} VaR"], row[f"{name} ES"] = var_es(
                asset_losses(sim, weights).sum(axis=1), level)
        rows.append(row)
    return pd.DataFrame(rows, index=returns.index[window:])


def kupiec(hits, level):
    """H0: breaches happen with probability 1 - level. Returns the p-value."""
    n, k, p = len(hits), int(np.sum(hits)), 1 - level
    lr = 2 * (xlogy(k, k / n) + xlogy(n - k, 1 - k / n)
              - xlogy(k, p) - xlogy(n - k, 1 - p))
    return chi2.sf(max(lr, 0), 1)


def christoffersen(hits):
    """H0: a breach today does not change tomorrow's breach odds. Returns the p-value."""
    h = np.asarray(hits, dtype=int)
    prev, nxt = h[:-1], h[1:]
    n01, n11 = int(((prev == 0) & (nxt == 1)).sum()), int(((prev == 1) & (nxt == 1)).sum())
    n0, n1 = int((prev == 0).sum()), int((prev == 1).sum())
    if n0 == 0 or n1 == 0:
        return np.nan  # not testable

    def ll(k, n, p):
        return xlogy(k, p) + xlogy(n - k, 1 - p)

    lr = 2 * (ll(n01, n0, n01 / n0) + ll(n11, n1, n11 / n1)
              - ll(n01 + n11, n0 + n1, (n01 + n11) / (n0 + n1)))
    return chi2.sf(max(lr, 0), 1)


def summarise(bt, level):
    rows = {}
    for name in MODELS:
        hits = (bt["loss"] > bt[f"{name} VaR"]).to_numpy()
        rows[name] = {
            "breaches": int(hits.sum()),
            "expected": round(len(bt) * (1 - level), 1),
            "Kupiec p": kupiec(hits, level),
            "independence p": christoffersen(hits),
            # Near 1 is good; above 1 means breaches were worse than ES predicted.
            "breach loss / ES": (bt["loss"] / bt[f"{name} ES"])[hits].mean(),
        }
    return pd.DataFrame(rows).T

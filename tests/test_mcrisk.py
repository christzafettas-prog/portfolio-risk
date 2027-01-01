import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2, norm

from mcrisk.backtest import christoffersen, kupiec, rolling_backtest
from mcrisk.data import log_returns, synthetic_prices
from mcrisk.models import (BURN_IN, EWMA_LAMBDA, MODELS, ewma_variance, fit_t_df,
                           simulate_normal, simulate_t)
from mcrisk.risk import asset_losses, component_es, var_es

W = np.full(4, 0.25)


@pytest.fixture(scope="module")
def returns():
    return log_returns(synthetic_prices(700))


def test_normal_matches_closed_form(returns):
    x = returns.to_numpy()
    sim = simulate_normal(x, 10, 400_000, np.random.default_rng(1))
    var, es = var_es(-(sim @ W), 0.99)
    sigma = np.sqrt(10 * W @ np.cov(x, rowvar=False) @ W)
    z = norm.ppf(0.99)
    assert var == pytest.approx(sigma * z, rel=0.01)
    assert es == pytest.approx(sigma * norm.pdf(z) / 0.01, rel=0.01)


def test_t_simulation_keeps_covariance(returns):
    x = returns.to_numpy()
    sim = simulate_t(x, 1, 400_000, np.random.default_rng(1), df=8)
    np.testing.assert_allclose(sim.std(axis=0), x.std(axis=0, ddof=1), rtol=0.02)


def test_recovers_degrees_of_freedom():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((20_000, 3)) / np.sqrt(rng.chisquare(5, (20_000, 1)) / 5)
    assert fit_t_df(x) == pytest.approx(5, abs=0.4)


def test_ewma_matches_recursion(returns):
    x = returns.to_numpy()
    var = x[:BURN_IN].var(axis=0)
    for r in x[BURN_IN:]:
        var = EWMA_LAMBDA * var + (1 - EWMA_LAMBDA) * r**2
    np.testing.assert_allclose(ewma_variance(x)[-1], var)


@pytest.mark.parametrize("name", MODELS)
def test_components_sum_to_es(returns, name):
    sim = MODELS[name](returns.to_numpy(), 5, 20_000, np.random.default_rng(0))
    contrib = asset_losses(sim, W)
    var, es = var_es(contrib.sum(axis=1))
    assert es >= var > 0
    assert component_es(contrib).sum() == pytest.approx(es)


def test_kupiec():
    hits = np.zeros(1000, bool)
    hits[:10] = True
    assert kupiec(hits, 0.99) == pytest.approx(1)
    # Zero breaches: LR reduces to -2 n log(level)
    assert kupiec(np.zeros(250), 0.99) == pytest.approx(chi2.sf(-500 * np.log(0.99), 1))


def test_christoffersen_detects_clusters():
    clustered, spread = np.zeros(1000), np.zeros(1000)
    clustered[500:510] = 1
    spread[::100] = 1
    assert christoffersen(clustered) < 0.001
    assert christoffersen(spread) > 0.5


def test_backtest_has_no_lookahead(returns):
    """Changing the future must not change earlier forecasts."""
    changed = returns.copy()
    changed.iloc[600:] *= 10
    a = rolling_backtest(returns, W, n_sims=2000)
    b = rolling_backtest(changed, W, n_sims=2000)
    cols = [c for c in a if c != "loss"]
    # Day 600's forecast is made before day 600 is observed, so it is included.
    pd.testing.assert_frame_equal(a[cols].iloc[:101], b[cols].iloc[:101])

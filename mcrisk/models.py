"""Three ways to simulate joint asset returns.

Each simulate_* function takes a (days x assets) array of daily log returns and
returns an (n_sims x assets) array of cumulative log returns over the horizon.
Drift is set to zero: over short horizons it is tiny next to volatility and
its historical estimate is mostly noise.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import lfilter
from scipy.special import gammaln

EWMA_LAMBDA = 0.94  # RiskMetrics daily decay
BURN_IN = 30        # days used to initialise the EWMA variance


def simulate_normal(returns, horizon, n_sims, rng):
    """Multivariate normal, sample covariance. The sum of h days is N(0, h * cov)."""
    chol = np.linalg.cholesky(np.cov(returns, rowvar=False))
    return np.sqrt(horizon) * rng.standard_normal((n_sims, returns.shape[1])) @ chol.T


def fit_t_df(returns):
    """Degrees of freedom by maximum likelihood, covariance fixed at the sample one."""
    x = returns - returns.mean(axis=0)
    n, d = x.shape
    q = np.einsum("ij,ij->i", x @ np.linalg.inv(np.cov(x, rowvar=False)), x)

    def neg_loglik(v):
        return -(n * (gammaln((v + d) / 2) - gammaln(v / 2) - d / 2 * np.log(v - 2))
                 - (v + d) / 2 * np.log1p(q / (v - 2)).sum())

    return minimize_scalar(neg_loglik, bounds=(2.1, 100), method="bounded").x


def simulate_t(returns, horizon, n_sims, rng, df=None):
    """Multivariate Student-t: fat tails, and assets that crash together."""
    df = fit_t_df(returns) if df is None else df
    chol = np.linalg.cholesky(np.cov(returns, rowvar=False))
    total = np.zeros((n_sims, returns.shape[1]))
    for _ in range(horizon):
        # One chi-square per day shared by all assets creates tail dependence.
        # (df - 2) rather than df makes the covariance match the sample.
        scale = np.sqrt((df - 2) / rng.chisquare(df, size=(n_sims, 1)))
        total += scale * (rng.standard_normal(total.shape) @ chol.T)
    return total


def ewma_variance(returns):
    """Variance forecasts. Row t uses returns before t; the last row is for tomorrow."""
    start = returns[:BURN_IN].var(axis=0)
    lam = EWMA_LAMBDA
    later, _ = lfilter([1 - lam], [1, -lam], returns[BURN_IN:] ** 2, axis=0,
                       zi=lam * start[None, :])
    return np.vstack([start, later])


def simulate_fhs(returns, horizon, n_sims, rng):
    """Filtered historical simulation.

    Divide each day's returns by that day's forecast volatility, resample whole
    days (preserving cross-asset dependence), rescale by current volatility.
    """
    var = ewma_variance(returns)
    z = returns[BURN_IN:] / np.sqrt(var[:-1])
    z = z - z.mean(axis=0)
    path_var = np.tile(var[-1], (n_sims, 1))
    total = np.zeros((n_sims, returns.shape[1]))
    for _ in range(horizon):
        r = np.sqrt(path_var) * z[rng.integers(len(z), size=n_sims)]
        total += r
        path_var = EWMA_LAMBDA * path_var + (1 - EWMA_LAMBDA) * r**2
    return total


MODELS = {"Normal": simulate_normal, "Student-t": simulate_t, "FHS": simulate_fhs}

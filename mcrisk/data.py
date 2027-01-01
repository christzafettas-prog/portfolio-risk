"""Price loading. Everything downstream works on daily log returns."""
import numpy as np
import pandas as pd


def from_yahoo(tickers, start, end=None):
    import yfinance as yf  # optional: only needed for downloads

    raw = yf.download(list(tickers), start=start, end=end, auto_adjust=True, progress=False)
    if raw.empty:
        raise ValueError("No prices downloaded; check tickers, dates and connection")
    return raw["Close"][list(tickers)]


def from_csv(path):
    """CSV with a date column first, then one price column per asset."""
    return pd.read_csv(path, index_col=0, parse_dates=True)


def log_returns(prices):
    prices = prices.sort_index().dropna()  # keep only days every asset traded
    if (prices <= 0).any().any():
        raise ValueError("Prices must be positive")
    if len(prices) < 250:
        raise ValueError(f"Only {len(prices)} common price dates; need at least 250")
    return np.log(prices).diff().dropna()


def synthetic_prices(n_days=2000, seed=7):
    """SIMULATED prices with volatility clustering and fat tails (GARCH + Student-t).

    For demos and tests only. Results on this data say nothing about real markets.
    """
    rng = np.random.default_rng(seed)
    names = ["EQUITY_A", "EQUITY_B", "BOND", "GOLD"]
    daily_vol = np.array([0.011, 0.014, 0.004, 0.009])
    corr = np.array([[1, .75, -.2, .05], [.75, 1, -.15, .05],
                     [-.2, -.15, 1, .25], [.05, .05, .25, 1]])
    chol, df = np.linalg.cholesky(corr), 5
    alpha, beta = 0.09, 0.89
    long_run = daily_vol**2
    var, out = long_run.copy(), np.empty((n_days, 4))
    for t in range(n_days):
        fat = np.sqrt((df - 2) / rng.chisquare(df))  # shared: assets crash together
        out[t] = np.sqrt(var) * (chol @ rng.standard_normal(4)) * fat
        var = (1 - alpha - beta) * long_run + alpha * out[t] ** 2 + beta * var
    dates = pd.bdate_range("2018-01-01", periods=n_days)
    return pd.DataFrame(100 * np.exp(out.cumsum(axis=0)), index=dates, columns=names)

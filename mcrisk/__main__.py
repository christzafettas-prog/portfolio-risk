import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from .backtest import rolling_backtest, summarise
from .models import MODELS, fit_t_df
from .plots import backtest_plot, tail_plot
from .risk import asset_losses, component_es, mc_error, var_es


def main():
    p = argparse.ArgumentParser(prog="mcrisk", description="Monte Carlo portfolio risk")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--tickers", nargs="+", help="Yahoo Finance tickers")
    src.add_argument("--csv", help="price file: date column, then one column per asset")
    src.add_argument("--demo", action="store_true", help="use simulated prices")
    p.add_argument("--weights", nargs="+", type=float, help="default: equal weights")
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end")
    p.add_argument("--level", type=float, default=0.99)
    p.add_argument("--horizon", type=int, default=10, help="trading days")
    p.add_argument("--window", type=int, default=500, help="days of history used to fit")
    p.add_argument("--sims", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    a = p.parse_args()
    if not 0.5 < a.level < 1:
        p.error("--level must be between 0.5 and 1, e.g. 0.99")
    if a.horizon < 1 or a.window < 100 or a.sims < 10_000:
        p.error("need --horizon >= 1, --window >= 100 and --sims >= 10000")

    if a.demo:
        prices = data.synthetic_prices()
    elif a.csv:
        prices = data.from_csv(a.csv)
    else:
        prices = data.from_yahoo(a.tickers, a.start, a.end)
    returns = data.log_returns(prices)
    n = returns.shape[1]
    w = np.full(n, 1 / n) if a.weights is None else np.array(a.weights)
    if len(w) != n or not np.isclose(w.sum(), 1):
        p.error(f"--weights needs {n} numbers that sum to 1")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    note = " (simulated data)" if a.demo else ""
    rng = np.random.default_rng(a.seed)
    recent = returns.to_numpy()[-a.window:]
    table, parts, losses = {}, {}, {}
    for name, simulate in MODELS.items():
        contrib = asset_losses(simulate(recent, a.horizon, a.sims, rng), w)
        losses[name] = contrib.sum(axis=1)
        var, es = var_es(losses[name], a.level)
        se_var, se_es = mc_error(losses[name], a.level)
        table[name] = {"VaR": var, "VaR s.e.": se_var, "ES": es, "ES s.e.": se_es}
        parts[name] = component_es(contrib, a.level) / es
    table = pd.DataFrame(table).T
    parts = pd.DataFrame(parts, index=returns.columns)

    print(f"{len(returns)} daily returns, {returns.index[0]:%Y-%m-%d} to "
          f"{returns.index[-1]:%Y-%m-%d}{note}")
    print(f"Fitted Student-t degrees of freedom: {fit_t_df(recent):.1f}")
    print(f"\n{a.horizon}-day risk at {a.level:.1%}\n{table.map('{:.2%}'.format)}")
    print(f"\nShare of Expected Shortfall by asset\n{parts.map('{:.1%}'.format)}")
    table.to_csv(out / "risk.csv")
    parts.to_csv(out / "es_contributions.csv")
    tail_plot(losses, a.level, a.horizon, out / "tail.png", note)

    if len(returns) <= a.window:
        print("\nBacktest skipped: not enough history beyond the fitting window")
        return
    bt = rolling_backtest(returns, w, a.level, a.window, seed=a.seed)
    summary = summarise(bt, a.level)
    print(f"\nOne-day backtest over {len(bt)} days\n{summary.round(3).to_string()}")
    bt.to_csv(out / "backtest_daily.csv")
    summary.to_csv(out / "backtest_summary.csv")
    backtest_plot(bt, a.level, out / "backtest.png", note)


if __name__ == "__main__":
    main()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

COLORS = {"Normal": "#257de0", "Student-t": "#f47230", "FHS": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "axes.titleweight": "bold"})


def tail_plot(losses, level, horizon, path, note=""):
    """Chance of losing more than x, log scale: this is where the models disagree."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, x in losses.items():
        x = np.sort(x)
        prob = 1 - np.arange(1, len(x) + 1) / (len(x) + 1)
        keep = (prob < 0.2) & (prob > 20 / len(x))  # drop the noisy last 20 points
        ax.plot(x[keep], prob[keep], color=COLORS[name], lw=2, label=name)
    ax.axhline(1 - level, color=MUTED, lw=1, ls="--")
    ax.text(0.995, 1 - level, f"{level:.1%} VaR level", color=MUTED, va="bottom", ha="right",
            transform=ax.get_yaxis_transform())
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(color=GRID, lw=0.6)
    ax.set(xlabel=f"{horizon}-day portfolio loss", ylabel="Probability of a larger loss")
    ax.set_title("Loss tail by model" + note)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def backtest_plot(bt, level, path, note=""):
    names = list(COLORS)
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True, sharey=True)
    for ax, name in zip(axes, names):
        var, hit = bt[f"{name} VaR"], bt["loss"] > bt[f"{name} VaR"]
        ax.plot(bt.index, -bt["loss"], color="#b8b8b8", lw=0.6, label="Daily return")
        ax.plot(bt.index, -var, color=COLORS[name], lw=1.6, label="VaR forecast")
        ax.plot(bt.index[hit], -bt["loss"][hit], "o", color=INK, ms=4, label="Breach")
        ax.set_title(f"{name}: {hit.sum()} breaches, {len(bt) * (1 - level):.0f} expected",
                     fontsize=10)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color=GRID, lw=0.6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(f"One-day {level:.1%} VaR backtest" + note, x=0.01, ha="left", weight="bold")
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

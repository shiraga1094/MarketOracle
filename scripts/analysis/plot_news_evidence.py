"""Plot paired news effects and the contrast between historical and fresh ranking."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def forest(ax, rows, xlabel, xlim, fmt):
    y = np.arange(len(rows))[::-1]
    estimate = np.array([row[1] for row in rows])
    lower, upper = (np.array([row[i] for row in rows]) for i in (2, 3))
    ax.axvline(0, color="#9cabb7", linewidth=1.25, zorder=1)
    for i, ypos in enumerate(y):
        color = "#a14836" if estimate[i] < 0 else "#056d72"
        ax.errorbar(estimate[i], ypos, xerr=[[estimate[i] - lower[i]], [upper[i] - estimate[i]]],
                    color=color, linewidth=2.0, capsize=4, marker="o", markersize=6, zorder=3)
        ax.annotate(fmt.format(estimate[i]), (upper[i], ypos), xytext=(8, 0),
                    textcoords="offset points", va="center", color=color, fontsize=10)
    ax.set_yticks(y, [row[0] for row in rows])
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel, loc="left")
    ax.grid(axis="x", color="#e5e9ef")
    ax.tick_params(axis="both", which="both", length=0, pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    historical = pd.read_csv(args.reports / "r43_news_evidence.csv").query("segment == 'overall'")
    historic = historical.set_index("comparison")
    mse = [
        (name, row["mse_gain_pct"], row["mse_ci5_lo"], row["mse_ci5_hi"])
        for name, row in (
            ("Cash prices + overnight news", historic.loc["現貨控制・MSE"]),
            ("Strong futures baseline + news", pd.read_csv(
                args.reports / "r42_strong_controls/pooled.csv"
            ).query("variant == 'own_finbert'").rename(
                columns={"mse_ci_lo": "mse_ci5_lo", "mse_ci_hi": "mse_ci5_hi"}
            ).iloc[0]),
            ("News cutoff moved to 08:45", historic.loc["提早十五分鐘截止"]),
            ("Headline content vs. counts", historic.loc["最強行情版・篇數對照"]),
            ("Correct stock vs. shuffled", historic.loc["最強行情版・打亂對照"]),
        )
    ]
    population = pd.read_csv(args.reports / "r49_population_check/pooled.csv").set_index("population")
    fresh = pd.read_csv(args.reports / "r59_holdout_summary/ranking.csv").set_index("window")
    rank = [(label, row.ic_gain, row.ic_ci_lo, row.ic_ci_hi)
            for label, row in (
                ("Historical · all stocks (687 days)", population.loc["historical_all"]),
                ("Historical · same 12 (686 days)", population.loc["historical_same_12"]),
                ("Fresh · same 12 (24 days)", fresh.loc["all_fresh"]),
            )]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.labelcolor": "#344351", "text.color": "#263746",
                         "xtick.color": "#526575", "ytick.color": "#344351"})
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 7.4), gridspec_kw={"height_ratios": [1.3, 1.0]})
    fig.subplots_adjust(left=0.37, right=0.93, top=0.83, bottom=0.14, hspace=0.66)
    forest(axes[0], mse, "Relative test MSE reduction (%)", (-0.03, 0.69), "{:+.2f}%")
    axes[0].set_title("A   Matched comparisons on the six historical folds", loc="left", pad=14,
                      fontsize=13, fontweight="bold")
    forest(axes[1], rank, "Change in daily Rank IC", (-0.135, 0.060), "{:+.3f}")
    axes[1].set_title("B   Ranking gains and the fresh holdout", loc="left", pad=14,
                      fontsize=13, fontweight="bold")
    fig.text(0.06, 0.953, "Does overnight news add information?", fontweight="bold", fontsize=19)
    fig.text(0.06, 0.91, "Positive estimates favor news. Intervals use paired five-trading-day blocks.",
             color="#526575", fontsize=11)
    fig.text(0.06, 0.045, "Historical results: 2024–November 2026. Fresh holdout: November 9–December 10, 2026.",
             color="#526575", fontsize=10)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()

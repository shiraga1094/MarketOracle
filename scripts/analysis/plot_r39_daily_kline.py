"""Reproduce r39's 60.804% classifier and overlay its daily calls on actual candles."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from r37_local_ridge import ALPHAS, design, fold_split, local_inputs
from r38_overnight import nasdaq_overnight, night_return
from r39_preopen import opening_gap
from marketoracle.data.prices import load_local_prices
from marketoracle.config import resolve
from marketoracle.metrics import directional_accuracy


def predictions(public):
    cfg, bank, price = local_inputs()
    days = bank.panel.dates
    folder = public / "taifex/TX"
    signals = pd.DataFrame({
        "night": night_return(folder).reindex(days),
        "open": opening_gap(folder).reindex(days),
        "nasdaq": nasdaq_overnight(public / "fred/NASDAQCOM.csv", days),
    }).iloc[bank.t_idx + 1]
    night = signals["night"].fillna(0).to_numpy()
    opening = signals["open"].fillna(signals["night"]).fillna(0).to_numpy()
    compact = np.column_stack((opening, opening - night, signals["nasdaq"].fillna(0),
                               price[:, 0], price[:, 6]))
    y = bank.y.astype(float)
    outputs = []
    for fold in cfg["evaluation"]["folds"]:
        split = fold_split(bank, fold, cfg["evaluation"]["val_months"])
        train, val, test = (split[k] for k in ("train", "val", "test"))
        x = design(compact, None, train)
        fit_rows = train[y[train] != 0]
        candidates = [LogisticRegression(C=100 / (alpha * len(train)), solver="lbfgs")
                      .fit(x[fit_rows], y[fit_rows] > 0) for alpha in ALPHAS]
        selected = max(candidates, key=lambda model: directional_accuracy(y[val], model.decision_function(x[val])))
        score = selected.decision_function(x[test])
        outputs.append(pd.DataFrame({
            "date": days[bank.t_idx[test] + 1], "stock": bank.stocks[test],
            "fold": fold["name"], "actual_return": y[test], "predicted_direction": np.where(score > 0, 1, -1),
            "decision_score": score,
        }))
    result = pd.concat(outputs, ignore_index=True)
    accuracy = directional_accuracy(result["actual_return"].to_numpy(), result["decision_score"].to_numpy())
    if not np.isclose(accuracy, 0.60804020, atol=1e-6):
        raise ValueError(f"r39 parity failed: {accuracy:.8f}")
    return cfg, result


def chart(candles, output, last_days):
    selected = candles.tail(last_days).copy().reset_index(drop=True)
    fig, (ax, calls) = plt.subplots(2, 1, figsize=(15, 7), sharex=True,
                                    gridspec_kw={"height_ratios": [4, 1], "hspace": 0.04})
    up_color, down_color = "#267c78", "#b45b4e"
    for i, row in selected.iterrows():
        actual_up = row.close >= row.open
        color = up_color if actual_up else down_color
        ax.vlines(i, row.low, row.high, color=color, linewidth=1.2)
        lower = min(row.open, row.close)
        height = max(abs(row.close - row.open), 0.02)
        ax.add_patch(Rectangle((i - 0.30, lower), 0.60, height, facecolor=color, edgecolor=color))
        for level, direction in ((1, np.sign(row.actual_return)), (0, row.predicted_direction)):
            tile_color = up_color if direction > 0 else down_color if direction < 0 else "#929ba2"
            calls.add_patch(Rectangle((i - 0.42, level - 0.35), 0.84, 0.70,
                                      facecolor=tile_color, edgecolor="white", linewidth=0.45))
        if row.predicted_direction != np.sign(row.actual_return):
            calls.scatter(i, 0.5, marker="x", s=26, color="#202a33", linewidths=1.15)
    ax.set_xlim(-1, len(selected))
    ax.set_ylim(selected.low.min() * 0.99, selected.high.max() * 1.01)
    positions = list(range(0, len(selected), 5))
    ax.set_ylabel("Price (TWD)")
    ax.set_title(f"{selected.stock.iloc[0]} | r39 daily direction calls vs actual OHLC", loc="left", fontsize=13)
    ax.text(1, 1.015, "Tiles: teal = rise, red = fall    × = incorrect forecast",
            transform=ax.transAxes, ha="right", fontsize=8.5, color="#52606b")
    ax.grid(axis="y", color="#e4e7e9", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    calls.set_ylim(-0.5, 1.5)
    calls.set_yticks([0, 1], ["Prediction", "Ground truth"])
    calls.set_xticks(positions, [selected.loc[i, "date"].strftime("%m-%d") for i in positions])
    calls.set_xlabel("2026 test date")
    calls.spines[["top", "right", "left"]].set_visible(False)
    calls.tick_params(axis="y", length=0)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, default=Path("data/raw/Dataset/external"))
    parser.add_argument("--out", type=Path, default=Path("reports/figures/marketoracle/r39_daily_kline"))
    parser.add_argument("--days", type=int, default=50)
    args = parser.parse_args()
    cfg, pred = predictions(args.public)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(args.out.with_name(args.out.name + "_predictions.csv.gz"), index=False)
    prices = load_local_prices(resolve(cfg, "raw"), "2026-01-01")
    for stock in ("8069", "3293"):
        actual = prices[prices.stock_id == stock].rename(columns={"stock_id": "stock"})
        joined = pred[pred.stock == stock].merge(actual, on=["date", "stock"], validate="one_to_one")
        joined = joined.dropna(subset=["open", "high", "low", "close"])
        if len(joined) < args.days:
            raise ValueError(f"Only {len(joined)} actual candles for {stock}")
        fig = chart(joined, args.out, args.days)
        fig.savefig(args.out.with_name(args.out.name + f"_{stock}.png"), dpi=300)
        fig.savefig(args.out.with_name(args.out.name + f"_{stock}.pdf"))
        plt.close(fig)
    print(f"Verified pooled r39 DA: 60.804020%; predictions: {len(pred)}")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()

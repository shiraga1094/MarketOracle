"""Summarize paired news evidence, block-size sensitivity and year/fold stability."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from r40_news_ablation import bootstrap, paired_daily
from marketoracle.metrics import directional_accuracy


def compare(data, kind, variant, reference, label):
    models = data.query("kind == @kind")
    pred = models.query("variant == @variant").reset_index(drop=True)
    ref = models.query("variant == @reference").reset_index(drop=True)
    daily = paired_daily(pred, ref)
    rows = []
    selectors = [("overall", np.ones(len(pred), bool))]
    selectors.extend((fold, pred["fold"].eq(fold).to_numpy()) for fold in pred["fold"].unique())
    selectors.extend((str(year), pred["date"].dt.year.eq(year).to_numpy())
                     for year in sorted(pred["date"].dt.year.unique()))
    selectors.append(("exclude_2026H2", pred["fold"].ne("2026H2").to_numpy()))
    for segment, mask in selectors:
        a, b = pred[mask], ref[mask]
        y, p, q = a["y"].to_numpy(), a["prediction"].to_numpy(), b["prediction"].to_numpy()
        row = {
            "comparison": label, "kind": kind, "news_variant": variant, "reference": reference,
            "segment": segment, "n": len(a), "days": a["date"].nunique(),
            "da_base": 100 * directional_accuracy(y, q),
            "da_news": 100 * directional_accuracy(y, p),
        }
        row["da_gain_pp"] = row["da_news"] - row["da_base"]
        if kind == "return":
            mse_model, mse_ref = np.mean((y - p) ** 2), np.mean((y - q) ** 2)
            row.update(mse_base_x1e4=mse_ref * 1e4, mse_news_x1e4=mse_model * 1e4,
                       mse_gain_pct=100 * (1 - mse_model / mse_ref),
                       mae_gain_pct=100 * (1 - np.mean(abs(y - p)) / np.mean(abs(y - q))))
        if segment == "overall":
            for block in (1, 5, 10, 20):
                da_ci, mse_ci = bootstrap(daily, block=block)
                row[f"da_ci{block}_lo"], row[f"da_ci{block}_hi"] = da_ci
                if kind == "return":
                    row[f"mse_ci{block}_lo"], row[f"mse_ci{block}_hi"] = mse_ci
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finbert", type=Path, required=True)
    parser.add_argument("--strong", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tables = {
        "compact": pd.read_csv(args.finbert, parse_dates=["date"]),
        "strong": pd.read_csv(args.strong, parse_dates=["date"]),
    }
    comparisons = (
        ("compact", "direction", "open_cash_news", "open_cash_base", "現貨控制・方向"),
        ("compact", "return", "open_cash_news", "open_cash_base", "現貨控制・MSE"),
        ("compact", "return", "close_news", "close_base", "13:30・MSE"),
        ("compact", "return", "open_own", "open_base", "完整行情精簡版・MSE"),
        ("compact", "return", "open_own", "open_shuffled_own", "正確配對相對打亂"),
        ("compact", "return", "open_own_peer", "open_base", "個股加同業"),
        ("strong", "return", "own_tone", "strong_base", "最強行情版・個股語氣"),
        ("strong", "return", "own_tone_0845", "strong_base", "提早十五分鐘截止"),
        ("strong", "return", "own_tone", "shuffled_tone", "最強行情版・打亂對照"),
        ("strong", "return", "own_tone", "activity", "最強行情版・篇數對照"),
    )
    rows = [row for table, kind, variant, reference, label in comparisons
            for row in compare(tables[table], kind, variant, reference, label)]
    report = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.out, index=False, float_format="%.8g")
    print(report.query("segment == 'overall'")[[
        "comparison", "da_gain_pp", "da_ci5_lo", "da_ci5_hi",
        "mse_gain_pct", "mse_ci5_lo", "mse_ci5_hi", "mae_gain_pct",
    ]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()

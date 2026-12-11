"""Report both untouched fresh windows and their pooled news effects."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from r49_population_check import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.reports
    sections = (
        ("nov09_nov27", "r40_fresh_finbert.csv", "r47_frozen_rank"),
        ("nov30_dec10", "r59_fresh_finbert.csv", "r59_fresh_rank"),
    )
    merged = []
    tables = []
    outcomes = []
    selected = None
    rank_selected = None
    for name, price_file, rank_folder in sections:
        r40 = pd.read_csv(root / price_file)
        price_selection = r40.set_index(["variant", "kind"])[["regularization", "news_scale", "val_da_pct"]]
        rank_selection = pd.read_csv(root / rank_folder / "pooled.csv").set_index("variant")[
            ["alpha_per_100", "news_scale", "val_idio_mse_x1e4"]
        ]
        if selected is not None:
            pd.testing.assert_frame_equal(selected, price_selection, check_exact=False, atol=1e-6)
            pd.testing.assert_frame_equal(rank_selected, rank_selection, check_exact=False, atol=1e-6)
        selected, rank_selected = price_selection, rank_selection
        rank = pd.read_csv(root / rank_folder / "paired_predictions.csv",
                           dtype={"stock": str}, parse_dates=["date", "target"])
        rank["fold"] = name
        merged.append(rank)
        y = rank.query("variant == 'base'")["y"]
        r40["window"] = name
        r40["nonzero"] = int((y != 0).sum())
        outcomes.append(r40)
    forecasts = pd.concat(merged, ignore_index=True)
    for name, df in [(label, frame) for (label, _, _), frame in zip(sections, merged)] + [
        ("all_fresh", forecasts),
    ]:
        stats = summarize(df.query("variant == 'own'"), df.query("variant == 'base'"))
        tables.append({"window": name, **stats})

    combined = pd.concat(outcomes, ignore_index=True)
    price = []
    for (kind, variant), group in combined.groupby(["kind", "variant"], sort=False):
        price.append({
            "window": "all_fresh", "kind": kind, "variant": variant,
            "n": group["n"].sum(), "days": group["days"].sum(), "nonzero": group["nonzero"].sum(),
            "test_da_pct": np.average(group["test_da_pct"], weights=group["nonzero"]),
            "test_mse_x1e4": np.average(group["test_mse_x1e4"], weights=group["n"]),
        })
    fields = list(price[0])
    price_summaries = pd.concat((combined[fields], pd.DataFrame(price)), ignore_index=True)
    args.out.mkdir(parents=True, exist_ok=True)
    ranking = pd.DataFrame(tables)
    ranking.to_csv(args.out / "ranking.csv", index=False, float_format="%.8g")
    price_summaries.to_csv(args.out / "forecast.csv", index=False, float_format="%.8g")
    print(ranking.round(5).to_string(index=False))
    print(price_summaries.query("variant in ['base','own']").round(5).to_string(index=False))


if __name__ == "__main__":
    main()

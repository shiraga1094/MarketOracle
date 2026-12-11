"""Check matched news effects after removing the most volatile or influential days."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from r40_news_ablation import paired_daily
from r41_stock_specific import daily_rank


def calculate(path, variant, baseline, label):
    forecasts = pd.read_csv(path, dtype={"stock": str}, parse_dates=["date"])
    news = forecasts.query("variant == @variant").reset_index(drop=True)
    ref = forecasts.query("variant == @baseline").reset_index(drop=True)
    daily = paired_daily(news, ref)
    volatility = news.assign(sq=lambda x: x["y"] ** 2).groupby(["fold", "date"])["sq"].mean()
    price_errors = news[["fold", "date"]].assign(
        mape_news=np.abs(np.expm1(news["prediction"] - news["y"])),
        mape_base=np.abs(np.expm1(ref["prediction"] - ref["y"])),
        n=1,
    ).groupby(["fold", "date"]).sum()
    daily = daily.join(price_errors)
    ic = daily_rank(news) - daily_rank(ref)
    daily["ic"] = ic
    rows = []
    masks = {"all": daily.index, "exclude_top_1pct_volatility": volatility.sort_values().index[:-7],
             "exclude_top_5pct_volatility": volatility.sort_values().index[:-35],
             "remove_10_most_favorable_days": daily["mse_gain"].sort_values().index[:-10]}
    for name, index in masks.items():
        used = daily.reindex(index)
        rows.append({"model": label, "scenario": name, "days": len(used),
                     "mse_gain_pct": 100 * used["mse_gain"].sum() / used["ref_sse"].sum(),
                     "rank_ic_gain": used["ic"].mean(),
                     "price_mape_base_pct": 100 * used["mape_base"].sum() / used["n"].sum(),
                     "price_mape_news_pct": 100 * used["mape_news"].sum() / used["n"].sum()})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-specific", type=Path, required=True)
    parser.add_argument("--strong", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frame = pd.DataFrame(calculate(args.stock_specific, "own_full", "base", "r41") +
                         calculate(args.strong, "own_finbert", "strong_base", "r42"))
    frame.to_csv(args.out, index=False, float_format="%.8g")
    print(frame.round(5).to_string(index=False))


if __name__ == "__main__":
    main()

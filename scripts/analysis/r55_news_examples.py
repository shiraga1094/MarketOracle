"""Extract matched successes and failures for qualitative explanation, not estimation."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from r37_local_ridge import CONFIG
from marketoracle.config import load_config, resolve
from marketoracle.data.news import load_news
from marketoracle.pipeline import shift_hour_rounded


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    preds = pd.read_csv(args.predictions, dtype={"stock": str}, parse_dates=["date"])
    base = preds.query("variant == 'base'").rename(columns={"prediction": "base"})
    text = preds.query("variant == 'own_full'").rename(columns={"prediction": "news"})
    paired = base[["date", "stock", "y", "base"]].merge(
        text[["date", "stock", "news"]], on=["date", "stock"], validate="one_to_one")
    days = pd.DatetimeIndex(paired["date"].unique()).sort_values()
    calendar = pd.Series(days[1:].append(pd.DatetimeIndex(["2026-11-06"])), index=days)
    paired["target"] = paired["date"].map(calendar)
    paired["change"] = paired["news"] - paired["base"]
    paired["gain"] = (paired["y"] - paired["base"]) ** 2 - (paired["y"] - paired["news"]) ** 2
    raw = resolve(load_config(CONFIG), "raw")
    shortlist = [paired.loc[paired["gain"] > 0].nlargest(80, "change", keep="all"),
                 paired.loc[paired["gain"] < 0].nsmallest(80, "change", keep="all")]
    stocks = sorted({s for group in shortlist for s in group["stock"]})
    news = shift_hour_rounded(load_news(raw, stocks))
    rows = []
    for kind, selection in zip(("improved_positive_update", "worsened_negative_update"), shortlist):
        count = 0
        used_days = set()
        for row in selection.itertuples(index=False):
            if row.target in used_days:
                continue
            start = row.date + pd.Timedelta(hours=13, minutes=30)
            end = row.target + pd.Timedelta(hours=9)
            pool = news.loc[(news["stock_id"] == row.stock) & (news["ts"] > start) & (news["ts"] < end)]
            if pool.empty:
                continue
            visible = pool.nlargest(3, "ts")
            rows.append({
                "case": kind, "stock": row.stock, "target": row.target,
                "base_pct": 100 * row.base, "news_pct": 100 * row.news, "actual_pct": 100 * row.y,
                "headlines_shown": " / ".join(
                    f"{v.ts:%m-%d %H:%M} {v.title}" for v in visible.itertuples(index=False)
                ),
            })
            used_days.add(row.target)
            count += 1
            if count == 3:
                break
    result = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False, float_format="%.8g")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()

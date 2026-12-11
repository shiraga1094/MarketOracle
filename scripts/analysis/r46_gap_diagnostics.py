"""Check whether the news ranking signal tracks the opening gap or intraday moves."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from r37_local_ridge import local_inputs
from r40_news_ablation import bootstrap, paired_daily
from r41_stock_specific import daily_rank
from marketoracle.data.prices import _num
from marketoracle.metrics import directional_accuracy


def official_candles(folder, schedule):
    rows = []
    for row in schedule.itertuples(index=False):
        path = folder / f"{row.target:%Y%m%d}.json.gz"
        with gzip.open(path, "rt", encoding="utf-8") as f:
            info = json.load(f)
        table = next(t for t in info["tables"] if "證券代號" in t.get("fields", []))
        fields = table["fields"]
        sid, opening, close = (fields.index(k) for k in ("證券代號", "開盤價", "收盤價"))
        rows.extend((row.date, row.target, entry[sid], _num(entry[opening]), _num(entry[close]))
                    for entry in table["data"])
    return pd.DataFrame(rows, columns=["date", "target", "stock", "open", "close"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    schedule = pd.read_csv(args.public / "schedule.csv", parse_dates=["date", "target"])
    _, bank, _ = local_inputs()
    calendar = pd.Series(bank.panel.dates[1:], index=bank.panel.dates[:-1])
    if not np.array_equal(schedule["target"].to_numpy(), calendar.reindex(schedule["date"]).to_numpy()):
        raise ValueError("Cash-open sample target dates differ from the original bank")
    candles = official_candles(args.public, schedule)
    preds = pd.read_csv(args.predictions, dtype={"stock": str}, parse_dates=["date"])
    preds = preds.query("variant in ['base', 'own_full']").merge(
        candles, on=["date", "stock"], how="inner", validate="many_to_one",
    )
    preds = preds[(preds["open"] > 0) & (preds["close"] > 0)].copy()
    stock_to_idx = {s: i for i, s in enumerate(bank.panel.stock_ids)}
    actual = bank.panel.close[bank.panel.dates.get_indexer(preds["target"]),
                              preds["stock"].map(stock_to_idx).to_numpy()]
    mismatches = ~np.isclose(preds["close"], actual)
    if mismatches.any():
        raise ValueError(f"Official cash close differs in {mismatches.sum()} paired rows")
    preds["intraday"] = np.log(preds["close"] / preds["open"])
    preds["gap"] = preds["y"] - preds["intraday"]
    table = []
    for target in ("y", "gap", "intraday"):
        x = preds.copy()
        x["y"] = x[target]
        ref = x.query("variant == 'base'").reset_index(drop=True)
        news = x.query("variant == 'own_full'").reset_index(drop=True)
        rank_ref, rank_news = daily_rank(ref), daily_rank(news)
        delta = (rank_news - rank_ref).dropna()
        rank_daily = pd.DataFrame({"direction_gain": delta, "mse_gain": 0, "ref_sse": 1, "nz": 1})
        rank_ci, _ = bootstrap(rank_daily, block=3)
        da_ci, _ = bootstrap(paired_daily(news, ref), block=3)
        table.append({
            "target": target, "n": len(news), "dates": news["date"].nunique(),
            "ic_base": rank_ref.mean(), "ic_news": rank_news.mean(), "ic_gain": delta.mean(),
            "ic_ci_lo": rank_ci[0] / 100, "ic_ci_hi": rank_ci[1] / 100,
            "da_base": 100 * directional_accuracy(ref["y"].to_numpy(), ref["prediction"].to_numpy()),
            "da_news": 100 * directional_accuracy(news["y"].to_numpy(), news["prediction"].to_numpy()),
            "da_ci_lo": da_ci[0], "da_ci_hi": da_ci[1],
        })
    output = pd.DataFrame(table)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.out, index=False, float_format="%.8g")
    print(output.round(5).to_string(index=False))


if __name__ == "__main__":
    main()

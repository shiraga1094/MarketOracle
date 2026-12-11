"""Check whether the historical ranking effect survives on the fresh-panel universe."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from r37_local_ridge import ROOT
from r40_news_ablation import bootstrap, paired_daily
from r41_stock_specific import daily_rank


def summarize(variant, baseline):
    result = {}
    news, ref = daily_rank(variant.reset_index(drop=True)), daily_rank(baseline.reset_index(drop=True))
    delta = (news - ref).dropna()
    rank_daily = pd.DataFrame({"direction_gain": delta, "mse_gain": 0, "ref_sse": 1, "nz": 1})
    rank_ci, _ = bootstrap(rank_daily)
    daily = paired_daily(variant, baseline)
    _, mse_ci = bootstrap(daily)
    _, diff, ref_sse, _ = daily.sum()
    result.update(n=len(variant), dates=len(delta), mean_ic_base=ref.mean(), mean_ic_news=news.mean(),
                  median_daily_ic_gain=delta.median(), ic_gain=delta.mean(),
                  ic_ci_lo=rank_ci[0] / 100, ic_ci_hi=rank_ci[1] / 100,
                  ic_days_better=int((delta > 0).sum()),
                  mse_gain_pct=100 * diff / ref_sse, mse_ci_lo=mse_ci[0], mse_ci_hi=mse_ci[1])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--fresh", type=Path, required=True)
    parser.add_argument("--universe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    stocks = json.loads(args.universe.read_text(encoding="utf-8"))
    hist = pd.read_csv(args.historical, dtype={"stock": str}, parse_dates=["date"])
    fresh = pd.read_csv(args.fresh, dtype={"stock": str}, parse_dates=["date"])
    rows = []
    counts = hist.query("variant == 'base'").groupby("date").size()
    complete = counts[counts == 50].index
    listing = pd.read_csv(ROOT / "data/raw/Dataset/external/top50_info.csv", dtype={"stock_id": str})
    semis = listing.loc[listing["industry_category"] == "半導體業", "stock_id"]
    populations = {
        "historical_all": hist,
        "historical_full_50_days": hist[hist["date"].isin(complete)],
        "historical_semiconductors": hist[hist["stock"].isin(semis)],
        "historical_non_semiconductors": hist[~hist["stock"].isin(semis)],
        "historical_without_tsmc": hist[hist["stock"] != "2330"],
        "historical_same_12": hist[hist["stock"].isin(stocks)],
        "historical_other_stocks": hist[~hist["stock"].isin(stocks)],
    }
    for label, pop in populations.items():
        base, own = pop.query("variant == 'base'"), pop.query("variant == 'own_full'")
        rows.append({"population": label, **summarize(own, base)})
    base, own = fresh.query("variant == 'base'"), fresh.query("variant == 'own'")
    rows.append({"population": "fresh_same_12", **summarize(own, base)})
    leave_one = []
    for day in own["date"].unique():
        test, ref = own[own["date"] != day], base[base["date"] != day]
        ic_gain = (daily_rank(test.reset_index(drop=True)) - daily_rank(ref.reset_index(drop=True))).mean()
        gain = 100 * (1 - np.sum((test["y"] - test["prediction"]) ** 2) /
                      np.sum((ref["y"] - ref["prediction"]) ** 2))
        leave_one.append({"removed_decision_date": day, "ic_gain": ic_gain, "mse_gain_pct": gain})
    args.out.mkdir(parents=True, exist_ok=True)
    totals = pd.DataFrame(rows)
    totals.to_csv(args.out / "pooled.csv", index=False, float_format="%.8g")
    pd.DataFrame(leave_one).to_csv(args.out / "fresh_leave_one_session_out.csv", index=False, float_format="%.8g")
    print(totals.round(5).to_string(index=False))
    print(pd.DataFrame(leave_one)[["ic_gain", "mse_gain_pct"]].agg(["min", "max"]))


if __name__ == "__main__":
    main()

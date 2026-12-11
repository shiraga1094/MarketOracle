"""Shuffle headlines within the same date and industry to isolate stock matching."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from r37_local_ridge import local_inputs
from r40_news_ablation import bootstrap, paired_daily, price_controls
from r40_news_features import build_features, lexicon, tagged_news
from r41_stock_specific import by_day_difference, daily_rank, stock_context
from r44_news_salience import fit_all
from marketoracle.config import resolve


def swap_industry(bank, news, industry):
    result = news.copy()
    eligible = np.zeros(len(news), bool)
    groups = pd.DataFrame({
        "date": bank.t_idx, "industry": industry.reindex(bank.stocks).to_numpy(),
        "row": np.arange(len(news)), "activity": news[:, 1],
    })
    for (_, sector), panel in groups.groupby(["date", "industry"], sort=False):
        if len(panel) < 2 or sector == "其他":
            continue
        # Sort by headline count and rotate within neighboring pairs. An odd
        # group ends with a 3-cycle, so every eligible label changes stocks.
        ids = panel.sort_values(["activity", "row"])["row"].to_numpy()
        paired = len(ids) if len(ids) % 2 == 0 else len(ids) - 3
        paired_ids = ids[:paired].reshape(-1, 2)[:, ::-1].ravel()
        permutation = np.concatenate((paired_ids, np.roll(ids[paired:], 1)))
        result[ids] = news[permutation]
        eligible[ids] = True
    return result, eligible


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public", type=Path, required=True)
    p.add_argument("--emb", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cfg, bank, price = local_inputs()
    news, universe, titles = tagged_news(resolve(cfg, "raw"))
    cache = np.load(args.emb)
    if not np.array_equal(cache["titles"], titles.to_numpy(dtype=str)):
        raise ValueError("Inconsistent cached titles")
    vectors = np.column_stack((lexicon(titles), cache["vectors"].astype(np.float32)))
    own = build_features(bank, news, universe, vectors, "next_open", use_peers=False)["own"]
    swapped, eligible = swap_industry(bank, own, universe["industry_category"])
    fixed_counts = np.column_stack((own[:, :2], swapped[:, 2:]))
    options = {"base": None, "matched": by_day_difference(own, bank.t_idx),
               "same_sector_shuffle": by_day_difference(swapped, bank.t_idx),
               "content_only_shuffle": by_day_difference(fixed_counts, bank.t_idx)}
    preopen = price_controls(bank, price, args.public)
    stock, market = stock_context(bank, price, preopen, universe)
    folds, preds = fit_all(bank, cfg["evaluation"], stock, market, options)
    selected = pd.MultiIndex.from_arrays((bank.dates[eligible], bank.stocks[eligible]))
    subset = pd.MultiIndex.from_frame(preds[["date", "stock"]]).isin(selected)
    rows = []
    for scope, data in (("all_stocks", preds), ("eligible_to_swap", preds[subset])):
        for variant, benchmark in (("matched", "base"), ("same_sector_shuffle", "base"),
                                   ("matched", "same_sector_shuffle"),
                                   ("content_only_shuffle", "base"),
                                   ("matched", "content_only_shuffle")):
            model, ref = data.query("variant == @variant"), data.query("variant == @benchmark")
            daily = paired_daily(model, ref)
            _, mse_gain, sse, _ = daily.sum()
            _, mse_ci = bootstrap(daily)
            ic = daily_rank(model.reset_index(drop=True))
            benchmark_ic = daily_rank(ref.reset_index(drop=True))
            delta = (ic - benchmark_ic).dropna()
            frame = pd.DataFrame({"direction_gain": delta, "mse_gain": 0, "ref_sse": 1, "nz": 1})
            ic_ci, _ = bootstrap(frame)
            rows.append({
                "scope": scope, "variant": variant, "reference": benchmark,
                "n": len(model), "days": len(delta), "ic_model": ic.mean(), "ic_reference": benchmark_ic.mean(),
                "ic_gain": delta.mean(), "ic_ci_lo": ic_ci[0] / 100, "ic_ci_hi": ic_ci[1] / 100,
                "mse_gain_pct": 100 * mse_gain / sse, "mse_ci_lo": mse_ci[0], "mse_ci_hi": mse_ci[1],
            })
    args.out.mkdir(parents=True, exist_ok=True)
    folds.to_csv(args.out / "folds.csv", index=False, float_format="%.8g")
    result = pd.DataFrame(rows)
    result.to_csv(args.out / "pooled.csv", index=False, float_format="%.8g")
    print(result.round(5).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()

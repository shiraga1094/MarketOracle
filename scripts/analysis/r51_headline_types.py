"""Separate fundamental headlines, recaps and forum posts in a matched news ablation."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from r37_local_ridge import local_inputs
from r40_news_ablation import price_controls
from r40_news_features import TERMS, build_features, lexicon, tagged_news
from r41_stock_specific import by_day_difference, stock_context
from r44_news_salience import fit_all, summarize
from marketoracle.config import resolve
from marketoracle.data.news import is_forum

PRICE_RECAP = "股價|漲停|跌停|大漲|大跌|漲逾|跌逾|收盤|收高|收低|飆漲|重挫|股價表現"
FUNDAMENTALS = TERMS[2] + "|" + TERMS[3] + "|併購|合併|收購|增資|財報電話會議"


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
    price_recap = news["title"].str.contains(PRICE_RECAP).to_numpy()
    fundamentals = news["title"].str.contains(FUNDAMENTALS).to_numpy()
    forum = is_forum(news)
    masks = {
        "r41": np.ones(len(news), bool),
        "ex_recap": ~price_recap,
        "recap_only": price_recap,
        "fundamental_only": fundamentals & ~price_recap & ~forum,
        "ex_forum": ~forum,
    }
    options = {"base": None}
    coverage = []
    for name, includes in masks.items():
        aggregate = build_features(bank, news[includes], universe, vectors, "next_open",
                                   use_peers=False)["own"]
        options[name] = by_day_difference(aggregate, bank.t_idx)
        coverage.append({"variant": name, "usable_stock_days": int((aggregate[:, 1] > 0).sum()),
                         "coverage_pct": 100 * np.mean(aggregate[:, 1] > 0),
                         "included_rows": int(includes.sum())})
    preopen = price_controls(bank, price, args.public)
    stock_x, market_x = stock_context(bank, price, preopen, universe)
    folds, predictions = fit_all(bank, cfg["evaluation"], stock_x, market_x, options)
    totals = summarize(predictions, benchmark="base")
    args.out.mkdir(parents=True, exist_ok=True)
    folds.to_csv(args.out / "folds.csv", index=False, float_format="%.8g")
    totals.to_csv(args.out / "pooled.csv", index=False, float_format="%.8g")
    pd.DataFrame(coverage).to_csv(args.out / "coverage.csv", index=False, float_format="%.8g")
    print(totals.query("segment == 'all'").round(5).to_string(index=False))
    print(pd.DataFrame(coverage).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()

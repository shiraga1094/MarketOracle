"""Compare a frozen early-training PCA basis against the r41 random projection."""
import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from r37_local_ridge import local_inputs
from r40_news_ablation import price_controls
from r40_news_features import build_features, lexicon, tagged_news
from r41_stock_specific import by_day_difference, stock_context
from r44_news_salience import event_features, fit_all, summarize
from marketoracle.config import resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--pca", type=Path, required=True)
    parser.add_argument("--random", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg, bank, price = local_inputs()
    news, universe, titles = tagged_news(resolve(cfg, "raw"))
    pca, random = np.load(args.pca), np.load(args.random)
    for data in (pca, random):
        if not np.array_equal(data["titles"], titles.to_numpy(dtype=str)):
            raise ValueError("Inconsistent cached titles")
    terms = lexicon(titles)
    vectors = np.column_stack((terms, pca["tone"].astype(np.float32),
                               random["vectors"][:, 3:].astype(np.float32),
                               pca["vectors"].astype(np.float32)))
    preopen = price_controls(bank, price, args.public)
    price_x, market_x = stock_context(bank, price, preopen, universe)
    x = build_features(bank, news, universe, vectors, "next_open", use_peers=False)["own"]
    salience = event_features(bank, news, universe, pca["tone"].astype(np.float32))
    early = 2 + terms.shape[1] + 3
    pca_start = early + random["vectors"].shape[1] - 3
    common = np.column_stack((x[:, :early], x[:, -1]))
    random_x = np.column_stack((x[:, :pca_start], x[:, -1]))
    options = {
        "base": None, "r41": random_x,
        "pca16": np.column_stack((common, x[:, pca_start:pca_start + 16])),
        "pca64": np.column_stack((common, x[:, pca_start:pca_start + 64])),
        "pca96": np.column_stack((common, x[:, pca_start:pca_start + 96])),
        "pca64_salience": np.column_stack((common, x[:, pca_start:pca_start + 64], salience)),
    }
    options = {name: by_day_difference(features, bank.t_idx) if features is not None else None
               for name, features in options.items()}
    folds, preds = fit_all(bank, cfg["evaluation"], price_x, market_x, options)
    total = summarize(preds)
    args.out.mkdir(parents=True, exist_ok=True)
    folds.to_csv(args.out / "folds.csv", index=False, float_format="%.8g")
    total.to_csv(args.out / "pooled.csv", index=False, float_format="%.8g")
    print("PCA fitted on", pca["train_titles"].item(), "titles before", pca["cutoff"].item())
    print(total.query("segment == 'all'").round(5).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()

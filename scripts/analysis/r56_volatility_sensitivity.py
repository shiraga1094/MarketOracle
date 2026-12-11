"""Check whether the news effect survives volatility-normalized residual training."""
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
    salience = event_features(bank, news, universe, cache["vectors"][:, :3].astype(np.float32))
    preopen = price_controls(bank, price, args.public)
    quiet = np.abs(preopen[:, 0]) <= 0.005
    stock, market = stock_context(bank, price, preopen, universe)
    choices = {
        "base": None,
        "news": by_day_difference(own, bank.t_idx),
        "news_salience": by_day_difference(np.column_stack((own, salience, salience * quiet[:, None])),
                                           bank.t_idx),
    }
    # Ex ante volatility, measured through the previous cash close.
    vol = np.clip(bank.x[:, -1, bank.panel.feat_names.index("vol20")], 0.008, 0.06)
    folds, predictions = fit_all(bank, cfg["evaluation"], stock, market, choices, vol_scale=vol)
    totals = summarize(predictions, benchmark="base")
    args.out.mkdir(parents=True, exist_ok=True)
    folds.to_csv(args.out / "folds.csv", index=False, float_format="%.8g")
    totals.to_csv(args.out / "pooled.csv", index=False, float_format="%.8g")
    print(totals.query("segment == 'all'").round(5).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()

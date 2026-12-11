"""Fit a rank target directly and test news with symmetric stock controls."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from threadpoolctl import threadpool_limits

from r37_local_ridge import fold_split, local_inputs
from r40_news_ablation import bootstrap, prediction_frame, price_controls, shuffle_stocks
from r40_news_features import build_features, lexicon, tagged_news
from r41_stock_specific import by_day_difference, choose_ridge, daily_rank, stock_context
from r44_news_salience import event_features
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
    event = event_features(bank, news, universe, cache["vectors"][:, :3].astype(np.float32))
    preopen = price_controls(bank, price, args.public)
    price_x, _ = stock_context(bank, price, preopen, universe)
    y_by_day = pd.Series(bank.y).groupby(bank.t_idx)
    scaled_rank = (y_by_day.rank().to_numpy() - 0.5) / y_by_day.transform("size").to_numpy()
    y_rank = ndtri(scaled_rank)
    variants = {"base": None, "activity": own[:, :2], "own": own,
                "own_salience": np.column_stack((own, event)),
                "shuffled": shuffle_stocks(bank, own)}
    variants = {name: by_day_difference(x, bank.t_idx) if x is not None else None
                for name, x in variants.items()}
    all_predictions = []
    rows = []
    for fold in cfg["evaluation"]["folds"]:
        sp = fold_split(bank, fold, cfg["evaluation"]["val_months"])
        tr, va, te = (sp[k] for k in ("train", "val", "test"))
        for name, x in variants.items():
            a, w, p_val, p_test = choose_ridge(price_x, x, y_rank, tr, va, te, bank.t_idx)
            val = prediction_frame(bank, va, name, "rank", fold["name"], p_val)
            test = prediction_frame(bank, te, name, "rank", fold["name"], p_test)
            all_predictions.append(test)
            rows.append({"variant": name, "fold": fold["name"], "n": len(te),
                         "alpha_per_100": a, "news_scale": w,
                         "val_rank_loss": np.mean((y_rank[va] - p_val) ** 2),
                         "val_ic": daily_rank(val).mean(), "test_ic": daily_rank(test).mean()})
        print("Fold", fold["name"], flush=True)
    predictions = pd.concat(all_predictions, ignore_index=True)
    baseline = daily_rank(predictions.query("variant == 'base'").reset_index(drop=True))
    means = []
    for name, data in predictions.groupby("variant", sort=False):
        ic = daily_rank(data.reset_index(drop=True))
        gains = (ic - baseline).dropna()
        as_daily_metric = pd.DataFrame({"direction_gain": gains, "mse_gain": 0,
                                        "ref_sse": 1, "nz": 1})
        ci, _ = bootstrap(as_daily_metric)
        means.append({"variant": name, "n": len(data), "ic": ic.mean(), "ic_gain": gains.mean(),
                      "ic_ci_lo": ci[0] / 100, "ic_ci_hi": ci[1] / 100})
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "folds.csv", index=False, float_format="%.8g")
    totals = pd.DataFrame(means)
    totals.to_csv(args.out / "pooled.csv", index=False, float_format="%.8g")
    print(totals.round(5).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()

"""Check news gains while embargoing all target-date morning headlines."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from r37_local_ridge import fold_split, local_inputs
from r40_news_ablation import bootstrap, fit_pair, paired_daily, prediction_frame
from r40_news_features import build_features, lexicon, tagged_news
from r42_strong_controls import full_r39_controls
from marketoracle.config import resolve


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public", type=Path, required=True)
    p.add_argument("--emb", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cfg, bank, price = local_inputs()
    news, universe, titles = tagged_news(resolve(cfg, "raw"))
    blob = np.load(args.emb)
    if not np.array_equal(blob["titles"], titles.to_numpy(dtype=str)):
        raise ValueError("Inconsistent cached titles")
    terms = lexicon(titles)
    vectors = np.column_stack((terms, blob["vectors"][:, :3].astype(np.float32)))
    variants = {"base": None}
    coverage = {}
    for clock in ("00:00", "06:00", "08:45", "09:00"):
        variants[clock] = build_features(bank, news, universe, vectors, "next_open",
                                         use_peers=False, open_time=clock)["own"]
        coverage[clock] = float(np.mean(variants[clock][:, 1] > 0))
    base = full_r39_controls(bank, price, args.public)
    y = bank.y.astype(float)
    collection = []
    for fold in cfg["evaluation"]["folds"]:
        sp = fold_split(bank, fold, cfg["evaluation"]["val_months"])
        tr, va, te = (sp[k] for k in ("train", "val", "test"))
        for clock, features in variants.items():
            _, _, _, tp = fit_pair(base, features, y, tr, va, te, "return")
            collection.append(prediction_frame(bank, te, clock, "return", fold["name"], tp))
        print("Fold", fold["name"], flush=True)
    predictions = pd.concat(collection, ignore_index=True)
    reference = predictions.query("variant == 'base'")
    result = []
    for clock, pred in predictions.groupby("variant", sort=False):
        daily = paired_daily(pred, reference)
        _, mg, sse, _ = daily.sum()
        _, ci = bootstrap(daily)
        result.append({
            "cutoff": clock, "n": len(pred), "days": pred["date"].nunique(),
            "stock_day_news_coverage_pct": 100 * coverage.get(clock, 0),
            "mse_x1e4": np.mean((pred["y"] - pred["prediction"]) ** 2) * 1e4,
            "mse_gain_pct": 100 * mg / sse, "ci_lo": ci[0], "ci_hi": ci[1],
        })
    table = pd.DataFrame(result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.8g")
    print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()

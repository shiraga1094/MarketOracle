"""Test whether a small nonlinear rank model extracts additional headline signal."""
import argparse
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from r37_local_ridge import fold_split, local_inputs
from r40_news_ablation import bootstrap, prediction_frame, price_controls, shuffle_stocks
from r40_news_features import build_features, lexicon, tagged_news
from r41_stock_specific import by_day_difference, daily_rank, stock_context
from r44_news_salience import event_features
from marketoracle.config import resolve

CHECKPOINTS = (15, 35, 70)


def fit_rank(x, y, bank, train, val, test, name, fold):
    best = None
    for leaves in (7, 15):
        model = HistGradientBoostingRegressor(
            max_iter=CHECKPOINTS[-1], max_leaf_nodes=leaves, min_samples_leaf=150,
            learning_rate=0.06, l2_regularization=6, early_stopping=False, random_state=52,
        ).fit(x[train], y[train])
        vals = model.staged_predict(x[val])
        tests = model.staged_predict(x[test])
        previous = 0
        for count in CHECKPOINTS:
            jump = count - previous
            previous = count
            vp = next(islice(vals, jump - 1, jump))
            tp = next(islice(tests, jump - 1, jump))
            ic = daily_rank(prediction_frame(bank, val, name, "rank", fold, vp)).mean()
            if best is None or ic > best[0]:
                best = ic, leaves, count, tp.copy()
    return best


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
    terms = lexicon(titles)
    vectors = np.column_stack((terms, cache["vectors"][:, :3].astype(np.float32)))
    own = build_features(bank, news, universe, vectors, "next_open", use_peers=False)["own"]
    event = event_features(bank, news, universe, cache["vectors"][:, :3].astype(np.float32))
    preopen = price_controls(bank, price, args.public)
    price_x, market_x = stock_context(bank, price, preopen, universe)
    base = np.column_stack((price_x, market_x))
    real = by_day_difference(np.column_stack((own, event)), bank.t_idx)
    placebo = by_day_difference(shuffle_stocks(bank, np.column_stack((own, event))), bank.t_idx)
    y_by_day = pd.Series(bank.y).groupby(bank.t_idx)
    y = ndtri((y_by_day.rank().to_numpy() - 0.5) / y_by_day.transform("size").to_numpy())
    choices = {"base": base, "news": np.column_stack((base, real)),
               "shuffled": np.column_stack((base, placebo))}
    all_predictions, rows = [], []
    for fold in cfg["evaluation"]["folds"]:
        sp = fold_split(bank, fold, cfg["evaluation"]["val_months"])
        tr, va, te = (sp[k] for k in ("train", "val", "test"))
        for name, x in choices.items():
            val_ic, leaves, count, test_score = fit_rank(x, y, bank, tr, va, te, name, fold["name"])
            frame = prediction_frame(bank, te, name, "rank", fold["name"], test_score)
            rows.append({"variant": name, "fold": fold["name"], "leaves": leaves, "rounds": count,
                         "n": len(te), "val_ic": val_ic, "test_ic": daily_rank(frame).mean()})
            all_predictions.append(frame)
        print("Fold", fold["name"], flush=True)
    predictions = pd.concat(all_predictions, ignore_index=True)
    ref = daily_rank(predictions.query("variant == 'base'").reset_index(drop=True))
    totals = []
    for name, data in predictions.groupby("variant", sort=False):
        ic = daily_rank(data.reset_index(drop=True))
        delta = (ic - ref).dropna()
        fake = pd.DataFrame({"direction_gain": delta, "mse_gain": 0, "ref_sse": 1, "nz": 1})
        ci, _ = bootstrap(fake)
        totals.append({"variant": name, "n": len(data), "ic": ic.mean(),
                       "ic_gain": delta.mean(), "ic_ci_lo": ci[0] / 100, "ic_ci_hi": ci[1] / 100})
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "folds.csv", index=False, float_format="%.8g")
    total = pd.DataFrame(totals)
    total.to_csv(args.out / "pooled.csv", index=False, float_format="%.8g")
    print(total.round(5).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()

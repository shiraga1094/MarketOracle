"""Evaluate LightGBM with and without news on the MarketOracle walk-forward splits."""

import argparse
from pathlib import Path

from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping
import numpy as np
import pandas as pd

from r37_local_ridge import fold_split, local_inputs
from r40_news_ablation import bootstrap, paired_daily, prediction_frame
from r40_news_features import build_features, lexicon, tagged_news
from r41_stock_specific import daily_rank
from r42_strong_controls import full_r39_controls
from marketoracle.config import resolve
from marketoracle.metrics import directional_accuracy


def fit_predict(features, y, split, kind):
    train, val, test = (split[key] for key in ("train", "val", "test"))
    settings = dict(n_estimators=300, num_leaves=15, min_child_samples=150,
                    learning_rate=0.03, reg_lambda=5, verbosity=-1, n_jobs=2,
                    deterministic=True, force_col_wise=True, random_state=61)
    if kind == "direction":
        train = train[y[train] != 0]
        val = val[y[val] != 0]
        model = LGBMClassifier(**settings)
        targets = (y > 0).astype(int)
        metric = "binary_logloss"
    else:
        model = LGBMRegressor(**settings)
        targets = y
        metric = "l2"
    model.fit(features.iloc[train], targets[train],
              eval_X=features.iloc[val], eval_y=targets[val], eval_metric=metric,
              callbacks=[early_stopping(25, verbose=False)])
    samples = features.iloc[test]
    prediction = (model.predict_proba(samples)[:, 1] - 0.5
                  if kind == "direction" else model.predict(samples))
    return prediction, model.best_iteration_


def finite_daily_rank(pred):
    groups = pred.groupby(["fold", "date"])
    usable = (groups["prediction"].transform("nunique") > 1) & (groups["y"].transform("nunique") > 1)
    return daily_rank(pred.loc[usable].reset_index(drop=True))


def summary(pred, ref, ranks=None):
    kind = pred["kind"].iloc[0]
    da_ci, mse_ci = bootstrap(paired_daily(pred, ref))
    row = dict(kind=kind, variant=pred["variant"].iloc[0], n=len(pred),
               days=pred["date"].nunique())
    if kind == "direction":
        da = directional_accuracy(pred["y"].to_numpy(), pred["prediction"].to_numpy())
        base_da = directional_accuracy(ref["y"].to_numpy(), ref["prediction"].to_numpy())
        row.update(da_pct=100 * da, da_gain_pp=100 * (da - base_da),
                   da_ci_lo=da_ci[0], da_ci_hi=da_ci[1])
    else:
        mse = np.mean((pred["y"] - pred["prediction"]) ** 2)
        base_mse = np.mean((ref["y"] - ref["prediction"]) ** 2)
        rank_delta = ranks[row["variant"]] - ranks["base"]
        paired = pd.DataFrame({"direction_gain": rank_delta, "mse_gain": 0,
                               "ref_sse": 1, "nz": 1}).dropna()
        rank_ci, _ = bootstrap(paired)
        row.update(mse_x1e4=1e4 * mse, mse_gain_pct=100 * (1 - mse / base_mse),
                   mse_ci_lo=mse_ci[0], mse_ci_hi=mse_ci[1],
                   rank_ic=ranks[row["variant"]].mean(), rank_days=len(ranks),
                   rank_gain=rank_delta.mean(),
                   rank_ci_lo=rank_ci[0] / 100, rank_ci_hi=rank_ci[1] / 100)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--emb", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cfg, bank, price = local_inputs()
    news, universe, titles = tagged_news(resolve(cfg, "raw"))
    with np.load(args.emb) as cache:
        if not np.array_equal(cache["titles"], titles.to_numpy(dtype=str)):
            raise ValueError("Inconsistent cached titles")
        vectors = np.column_stack((lexicon(titles), cache["vectors"][:, :3]))
    own = build_features(bank, news, universe, vectors, "next_open", use_peers=False)["own"]
    base = full_r39_controls(bank, price, args.public)
    variants = {"base": pd.DataFrame(base), "news": pd.DataFrame(np.column_stack((base, own)))}

    all_predictions, settings = [], []
    for fold in cfg["evaluation"]["folds"]:
        split = fold_split(bank, fold, cfg["evaluation"]["val_months"])
        for kind in ("return", "direction"):
            for variant, features in variants.items():
                pred, rounds = fit_predict(features, bank.y, split, kind)
                frame = prediction_frame(bank, split["test"], variant, kind, fold["name"], pred)
                all_predictions.append(frame)
                settings.append({"kind": kind, "variant": variant, "fold": fold["name"],
                                 "rounds": rounds})
        print("Fold", fold["name"], flush=True)

    predictions = pd.concat(all_predictions, ignore_index=True)
    pooled = []
    for kind, data in predictions.groupby("kind", sort=False):
        ref = data[data["variant"] == "base"]
        variants = data.groupby("variant", sort=False)
        ranks = None
        if kind == "return":
            ranks = pd.concat({name: finite_daily_rank(pred) for name, pred in variants},
                              axis=1, join="inner")
        for _, pred in variants:
            pooled.append(summary(pred, ref, ranks))
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(settings).to_csv(args.out / "folds.csv", index=False)
    result = pd.DataFrame(pooled)
    result.to_csv(args.out / "pooled.csv", index=False, float_format="%.8g")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()

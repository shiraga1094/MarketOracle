"""Reconstruct the r41 market/stock split and score it on the frozen fresh sample."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from r37_local_ridge import CONFIG, fold_split
from r40_frozen_holdout import (
    FIRST_TARGET, LAST_TARGET, controls, extended_bank, extra_news, read_json, representation,
)
from r40_news_ablation import bootstrap, paired_daily, prediction_frame, shuffle_stocks, standardize
from r40_news_features import build_features, tagged_news
from r41_stock_specific import by_day_difference, choose_ridge, daily_rank, stock_context
from marketoracle.config import load_config, resolve
from marketoracle.metrics import directional_accuracy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public", type=Path, required=True)
    p.add_argument("--fresh", type=Path, required=True)
    p.add_argument("--emb", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--first-target", type=pd.Timestamp, default=FIRST_TARGET)
    p.add_argument("--last-target", type=pd.Timestamp, default=LAST_TARGET)
    args = p.parse_args()
    stocks = read_json(args.fresh / "news_daily/universe.json")
    cfg = load_config(CONFIG, ["data.price_source=local"])
    bank, cash = extended_bank(cfg, args.fresh, stocks, args.last_target)
    news, universe, titles = tagged_news(
        resolve(cfg, "raw"), extra_news(args.fresh / "news_daily", stocks, args.last_target),
    )
    own = build_features(bank, news, universe, representation(titles, args.emb, args.last_target),
                         "next_open", use_peers=False)["own"]
    price = np.column_stack((bank.x[:, -1, :], bank.x[:, -2:-6:-1, 0],
                             bank.x[:, -2:-6:-1, 6])).astype(float)
    category = universe["industry_category"]
    price = np.column_stack((price, pd.get_dummies(category.reindex(bank.stocks)).to_numpy()))
    preopen = controls(bank, args.public, args.fresh)
    stock_base, market_base = stock_context(bank, price, preopen, universe)
    split = fold_split(bank, cfg["evaluation"]["folds"][-1], cfg["evaluation"]["val_months"])
    tr, va = split["train"], split["val"]
    targets = bank.panel.dates[bank.t_idx + 1]
    te = np.flatnonzero((targets >= args.first_target) & (targets <= args.last_target) & np.isin(bank.stocks, stocks))
    if not len(te) or len(te) != len(stocks) * targets[te].nunique():
        raise ValueError(f"Incomplete frozen holdout, got {len(te)} rows")
    dates = bank.t_idx
    y = bank.y.astype(float)
    daily_y = pd.Series(y).groupby(dates).transform("mean").to_numpy()
    residual = y - daily_y
    market_x = standardize(market_base, tr)
    daily_rows = tr[np.unique(dates[tr], return_index=True)[1]]
    market = Ridge(alpha=len(daily_rows) / 10).fit(market_x[daily_rows], daily_y[daily_rows])
    base_market = market.predict(market_x[te])
    intraday = np.log(cash["close"] / cash["open"]).reindex(
        pd.MultiIndex.from_arrays((targets[te], bank.stocks[te]))).to_numpy()
    results = []
    correct = []
    for name, features in (("base", None), ("count", own[:, :2]),
                           ("own", own), ("shuffled", shuffle_stocks(bank, own))):
        x = by_day_difference(features, dates) if features is not None else None
        a, w, val, test = choose_ridge(stock_base, x, residual, tr, va, te, dates)
        pred = prediction_frame(bank, te, name, "return", "fresh", base_market + test)
        if name == "base":
            ref = pred
        daily = paired_daily(pred, ref)
        da_ci, mse_ci = bootstrap(daily)
        yhat = pred["prediction"].to_numpy()
        ic = daily_rank(pred)
        delta_ic = (ic - daily_rank(ref)).dropna()
        ic_ci, _ = bootstrap(pd.DataFrame({"direction_gain": delta_ic, "mse_gain": 0, "ref_sse": 1, "nz": 1}))
        results.append({
            "variant": name, "n": len(pred), "days": pred["date"].nunique(),
            "alpha_per_100": a, "news_scale": w, "val_idio_mse_x1e4": np.mean((residual[va] - val) ** 2) * 1e4,
            "test_mse_x1e4": np.mean((y[te] - yhat) ** 2) * 1e4,
            "mse_gain_ci_lo": mse_ci[0], "mse_gain_ci_hi": mse_ci[1],
            "test_da_pct": 100 * directional_accuracy(y[te], yhat),
            "da_gain_ci_lo": da_ci[0], "da_gain_ci_hi": da_ci[1],
            "test_ic": ic.mean(), "ic_gain_ci_lo": ic_ci[0] / 100, "ic_gain_ci_hi": ic_ci[1] / 100,
            "gap_rank_ic": daily_rank(pred.assign(y=y[te] - intraday)).mean(),
            "intraday_rank_ic": daily_rank(pred.assign(y=intraday)).mean(),
        })
        correct.append(pred.assign(target=targets[te], open_to_close=intraday))
    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(results)
    table.to_csv(args.out / "pooled.csv", index=False, float_format="%.8g")
    daily = pd.concat(correct, ignore_index=True)
    daily.to_csv(args.out / "paired_predictions.csv", index=False, float_format="%.8g")
    print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()

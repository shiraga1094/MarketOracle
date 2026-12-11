"""Measure incremental news signal in stock-specific returns and cross-sectional ranks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from r37_local_ridge import ALPHAS, fold_split, local_inputs
from r40_news_ablation import (
    bootstrap, paired_daily, prediction_frame, price_controls, shuffle_stocks, standardize,
)
from r40_news_features import build_features, lexicon, tagged_news
from marketoracle.config import resolve
from marketoracle.metrics import directional_accuracy


def by_day_difference(values, days):
    table = pd.DataFrame(values)
    return table.to_numpy() - table.groupby(days).transform("mean").to_numpy()


def previous_news(bank, features):
    index = pd.MultiIndex.from_arrays((bank.t_idx, bank.s_idx))
    previous = pd.MultiIndex.from_arrays((bank.t_idx - 1, bank.s_idx))
    return pd.DataFrame(features, index=index).reindex(previous, fill_value=0).to_numpy()


def choose_ridge(base, extra, target, tr, va, te, decision_days):
    standard = standardize(base, tr)
    if extra is None:
        options = [(0, standard)]
    else:
        weighted = np.clip(standardize(extra, tr), -8, 8)
        options = [(w, np.column_stack((standard, weighted * w))) for w in (0.12, 0.35, 0.65)]
    best = None
    for weight, x in options:
        for a in ALPHAS:
            model = Ridge(alpha=a * len(tr) / 100, solver="lsqr").fit(x[tr], target[tr])
            p = by_day_difference(model.predict(x[va])[:, None], decision_days[va]).ravel()
            loss = np.mean((target[va] - p) ** 2)
            if best is None or loss < best[0]:
                best = loss, a, weight, p, by_day_difference(
                    model.predict(x[te])[:, None], decision_days[te]).ravel()
    return best[1:]


def daily_rank(pred):
    ranks = pred.groupby(["fold", "date"])[["y", "prediction"]].rank()
    ranks["fold"] = pred["fold"].to_numpy()
    ranks["date"] = pred["date"].to_numpy()
    return ranks.groupby(["fold", "date"]).apply(
        lambda g: g["y"].corr(g["prediction"]), include_groups=False,
    ).rename("ic")


def stock_context(bank, price, preopen, universe):
    panel = bank.panel
    mkt = pd.Series(panel.feats[:, 0, panel.feat_names.index("mkt_ret1")], index=panel.dates)
    stock = pd.DataFrame(panel.logret, index=panel.dates)
    variance = mkt.rolling(60, min_periods=30).var().clip(lower=1e-8)
    beta = stock.rolling(60, min_periods=30).cov(mkt).div(variance, axis=0).clip(-1, 4)
    beta = beta.fillna(1).to_numpy()[bank.t_idx, bank.s_idx]
    signal = preopen[:, 0]
    categories = pd.get_dummies(universe["industry_category"].reindex(bank.stocks)).to_numpy()
    days = bank.t_idx
    stock_base = by_day_difference(np.column_stack((
        price, beta, beta * signal, categories * signal[:, None],
    )), days)
    market_base = preopen[:, [0, 1, 2, 4]]
    return stock_base, market_base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--emb", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    cfg, bank, price = local_inputs()
    news, universe, titles = tagged_news(resolve(cfg, "raw"))
    cache = np.load(args.emb)
    if not np.array_equal(cache["titles"], titles.to_numpy(dtype=str)):
        raise ValueError("Inconsistent cached titles")
    vectors = np.column_stack((lexicon(titles), cache["vectors"].astype(np.float32)))
    aggregate = build_features(bank, news, universe, vectors, "next_open")
    own, peer = aggregate["own"], aggregate["peer"]
    candidates = {
        "base": None,
        "news_activity": own[:, :2],
        "own_tone": own[:, :22],
        "own_full": own,
        "own_peer": np.column_stack((own, peer)),
        "own_shuffled": shuffle_stocks(bank, own),
        "own_previous": previous_news(bank, own),
    }
    preopen = price_controls(bank, price, args.public)
    days = bank.t_idx
    stock_base, market_base = stock_context(bank, price, preopen, universe)
    y = bank.y.astype(float)
    daily_y = pd.Series(y).groupby(days).transform("mean").to_numpy()
    residual_y = y - daily_y
    metrics, predictions = [], []
    for fold in cfg["evaluation"]["folds"]:
        sp = fold_split(bank, fold, cfg["evaluation"]["val_months"])
        tr, va, te = (sp[k] for k in ("train", "val", "test"))
        market_x = standardize(market_base, tr)
        daily_rows = tr[np.unique(days[tr], return_index=True)[1]]
        market = Ridge(alpha=len(daily_rows) / 10).fit(market_x[daily_rows], daily_y[daily_rows])
        market_val, market_test = market.predict(market_x[va]), market.predict(market_x[te])
        for name, extra in candidates.items():
            news_x = by_day_difference(extra, days) if extra is not None else None
            alpha, weight, val, test = choose_ridge(stock_base, news_x, residual_y, tr, va, te, days)
            p = prediction_frame(bank, te, name, "return", fold["name"], market_test + test)
            predictions.append(p)
            metrics.append({
                "variant": name, "fold": fold["name"], "alpha_per_100": alpha, "news_scale": weight,
                "val_idio_mse_x1e4": np.mean((residual_y[va] - val) ** 2) * 1e4,
                "val_mse_x1e4": np.mean((y[va] - market_val - val) ** 2) * 1e4,
                "test_idio_mse_x1e4": np.mean((residual_y[te] - test) ** 2) * 1e4,
                "test_mse_x1e4": np.mean((y[te] - market_test - test) ** 2) * 1e4,
                "test_da_pct": 100 * directional_accuracy(y[te], market_test + test),
                "test_ic": daily_rank(p.reset_index(drop=True)).mean(),
            })
        print("Fold", fold["name"], flush=True)
    predictions = pd.concat(predictions, ignore_index=True)
    reference = predictions.query("variant == 'base'").reset_index(drop=True)
    ref_ic = daily_rank(reference)
    output = []
    for name, p in predictions.groupby("variant", sort=False):
        daily = paired_daily(p, reference)
        gain, mse_gain, ref_sse, nz = daily.sum()
        da_ci, mse_ci = bootstrap(daily)
        ic = daily_rank(p.reset_index(drop=True))
        delta_ic = (ic - ref_ic).dropna()
        # Rank IC contributes one value per day, regardless of number of tradable stocks.
        pseudo = pd.DataFrame({"direction_gain": delta_ic, "mse_gain": 0, "ref_sse": 1, "nz": 1})
        ic_ci, _ = bootstrap(pseudo)
        output.append({
            "variant": name, "n": len(p), "ic": ic.mean(),
            "ic_gain": delta_ic.mean(), "ic_ci_lo": ic_ci[0] / 100, "ic_ci_hi": ic_ci[1] / 100,
            "da_pct": 100 * directional_accuracy(p["y"].to_numpy(), p["prediction"].to_numpy()),
            "da_gain_pp": 100 * gain / nz, "da_ci_lo": da_ci[0], "da_ci_hi": da_ci[1],
            "mse_x1e4": np.mean((p["y"] - p["prediction"]) ** 2) * 1e4,
            "mse_gain_pct": 100 * mse_gain / ref_sse, "mse_ci_lo": mse_ci[0], "mse_ci_hi": mse_ci[1],
        })
    args.out.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(args.out / "folds.csv", index=False, float_format="%.8g")
    totals = pd.DataFrame(output)
    totals.to_csv(args.out / "pooled.csv", index=False, float_format="%.8g")
    predictions.to_csv(args.scratch / "predictions.csv.gz", index=False)
    print(totals.round(5).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()

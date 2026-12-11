"""Separate overnight headline concentration, salience and market-regime effects."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from r37_local_ridge import fold_split, local_inputs
from r40_news_ablation import bootstrap, paired_daily, prediction_frame, price_controls, standardize
from r40_news_features import build_features, lexicon, tagged_news
from r41_stock_specific import by_day_difference, choose_ridge, daily_rank, stock_context
from marketoracle.config import resolve
from marketoracle.data.dataset import news_cutoffs
from marketoracle.data.news import NewsIndex
from marketoracle.metrics import directional_accuracy


def event_features(bank, news, universe, tone):
    dates = bank.panel.dates
    end = news_cutoffs(dates, mode="next_open")
    close = news_cutoffs(dates, mode="close")
    news = news.assign(row_id=np.arange(len(news)))
    idx = NewsIndex(news, news["row_id"].to_numpy())
    language = news["title"].str.normalize("NFKC").str.lower().str.replace(
        r"[^\w\u4e00-\u9fff]", "", regex=True,
    )
    direct = np.fromiter(
        (isinstance(name, str) and bool(name) and name in title
         for name, title in zip(news["stock_id"].map(universe["stock_name"]), news["title"])),
        dtype=bool, count=len(news),
    )
    signature = pd.factorize(language)[0]
    pos, neg = tone[news["text_id"].to_numpy(), 1:3].T
    output = np.zeros((len(bank), 14), dtype=np.float32)
    for i, (day, stock) in enumerate(zip(bank.t_idx, bank.stocks)):
        ids, ts = idx.window(stock, end[day], int(end[day] - close[day]), 50)
        if not len(ids):
            continue
        # Retain the earliest near-identical wording in the overnight window.
        first = np.sort(np.unique(signature[ids[::-1]], return_index=True)[1])
        ids, ts = ids[::-1][first], ts[::-1][first]
        weight = np.exp2((ts - end[day]) / 21600)
        signed = pos[ids] - neg[ids]
        morning = ts >= end[day] - 4 * 3600
        named = direct[ids]
        output[i] = (
            float(np.max(pos[ids])), float(np.max(neg[ids])),
            float(np.sum(weight * (signed > 0.5))), float(np.sum(weight * (signed < -0.5))),
            float(np.sum(weight * signed)), float(np.sum(weight * np.abs(signed))),
            float(np.sum(weight[morning] * signed[morning])), float(np.sum(weight[~morning] * signed[~morning])),
            float(np.sum(weight[named] * signed[named])), float(np.sum(weight[~named] * signed[~named])),
            np.log1p(morning.sum()), np.log1p((~morning).sum()), np.log1p(named.sum()),
            np.log1p(len(ids)),
        )
    return output


def fit_all(bank, evaluation, price, market, options, vol_scale=None):
    days = bank.t_idx
    y = bank.y.astype(float)
    daily_y = pd.Series(y).groupby(days).transform("mean").to_numpy()
    residual = y - daily_y
    training_target = residual if vol_scale is None else residual / vol_scale
    rows = []
    store = []
    for fold in evaluation["folds"]:
        parts = fold_split(bank, fold, evaluation["val_months"])
        tr, va, te = (parts[k] for k in ("train", "val", "test"))
        market_x = standardize(market, tr)
        daily_rows = tr[np.unique(days[tr], return_index=True)[1]]
        model = Ridge(alpha=len(daily_rows) / 10).fit(market_x[daily_rows], daily_y[daily_rows])
        market_test = model.predict(market_x[te])
        for name, features in options.items():
            a, w, vp, tp = choose_ridge(price, features, training_target, tr, va, te, days)
            if vol_scale is not None:
                vp = by_day_difference((vp * vol_scale[va])[:, None], days[va]).ravel()
                tp = by_day_difference((tp * vol_scale[te])[:, None], days[te]).ravel()
            actual = market_test + tp
            pred = prediction_frame(bank, te, name, "return", fold["name"], actual)
            pred["weak_market"] = np.abs(market[te, 0]) <= 0.005
            store.append(pred)
            rows.append({
                "variant": name, "fold": fold["name"], "alpha_per_100": a, "news_scale": w,
                "val_idio_mse_x1e4": np.mean((residual[va] - vp) ** 2) * 1e4,
                "test_mse_x1e4": np.mean((y[te] - actual) ** 2) * 1e4,
                "test_da_pct": directional_accuracy(y[te], actual) * 100,
                "test_ic": daily_rank(pred).mean(),
            })
        print("Fold", fold["name"], flush=True)
    return pd.DataFrame(rows), pd.concat(store, ignore_index=True)


def summarize(predictions, benchmark=None):
    rows = []
    for name, segment in predictions.groupby("variant"):
        cutoffs = {"all": segment, "weak_market": segment[segment["weak_market"]],
                   "large_market": segment[~segment["weak_market"]]}
        for group, pred in cutoffs.items():
            base_name = benchmark or ("base" if name in ("base", "r41") else "r41")
            ref = predictions.query("variant == @base_name")
            if group != "all":
                ref = ref[ref["weak_market"] == (group == "weak_market")]
            daily = paired_daily(pred, ref)
            da_ci, mse_ci = bootstrap(daily)
            gain, mse_gain, ref_sse, nz = daily.sum()
            ic = daily_rank(pred.reset_index(drop=True))
            ic_gain = (ic - daily_rank(ref.reset_index(drop=True))).dropna()
            rank_daily = pd.DataFrame({"direction_gain": ic_gain, "mse_gain": 0, "ref_sse": 1, "nz": 1})
            ic_ci, _ = bootstrap(rank_daily)
            rows.append({
                "variant": name, "reference": base_name, "segment": group,
                "n": len(pred), "days": pred["date"].nunique(),
                "ic": ic.mean(), "ic_gain": ic_gain.mean(), "ic_ci_lo": ic_ci[0] / 100, "ic_ci_hi": ic_ci[1] / 100,
                "da_pct": 100 * directional_accuracy(pred["y"].to_numpy(), pred["prediction"].to_numpy()),
                "da_gain_pp": 100 * gain / nz, "da_ci_lo": da_ci[0], "da_ci_hi": da_ci[1],
                "mse_x1e4": np.mean((pred["y"] - pred["prediction"]) ** 2) * 1e4,
                "mse_gain_pct": 100 * mse_gain / ref_sse, "mse_ci_lo": mse_ci[0], "mse_ci_hi": mse_ci[1],
            })
    return pd.DataFrame(rows)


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
    text = build_features(bank, news, universe, vectors, "next_open", use_peers=False)["own"]
    salience = event_features(bank, news, universe, cache["vectors"][:, :3].astype(np.float32))
    preopen = price_controls(bank, price, args.public)
    weak = np.abs(preopen[:, 0]) <= 0.005
    stock_x, market_x = stock_context(bank, price, preopen, universe)
    options = {
        "base": None, "r41": text,
        "salience": np.column_stack((text, salience)),
        "regime": np.column_stack((text, salience, salience * weak[:, None])),
    }
    options = {name: by_day_difference(x, bank.t_idx) if x is not None else None
               for name, x in options.items()}
    folds, predictions = fit_all(bank, cfg["evaluation"], stock_x, market_x, options)
    totals = summarize(predictions)
    args.out.mkdir(parents=True, exist_ok=True)
    folds.to_csv(args.out / "folds.csv", index=False, float_format="%.8g")
    totals.to_csv(args.out / "pooled.csv", index=False, float_format="%.8g")
    print(totals.round(5).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()

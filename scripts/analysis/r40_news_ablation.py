"""Matched news ablations on the original time folds with paired daily uncertainty."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits

from r37_local_ridge import ALPHAS, CONFIG, fold_split, local_inputs, score
from r38_overnight import nasdaq_overnight, night_return
from r39_preopen import opening_gap
from r40_news_features import build_features, lexicon, tagged_news
from marketoracle.config import load_config, resolve
from marketoracle.metrics import directional_accuracy


def preopen_signals(bank, public):
    days = bank.panel.dates
    folder = public / "taifex/TX"
    signals = pd.DataFrame({
        "night": night_return(folder).reindex(days),
        "open": opening_gap(folder).reindex(days),
        "nasdaq": nasdaq_overnight(public / "fred/NASDAQCOM.csv", days),
    }).iloc[bank.t_idx + 1]
    return signals


def price_controls(bank, price, public):
    signals = preopen_signals(bank, public)
    night = signals["night"].fillna(0).to_numpy()
    opening = signals["open"].fillna(signals["night"]).fillna(0).to_numpy()
    return np.column_stack((opening, opening - night, signals["nasdaq"].fillna(0),
                            price[:, 0], price[:, 6]))


def standardize(x, train):
    return (x - x[train].mean(0)) / np.maximum(x[train].std(0), 1e-8)


def fit_pair(base, news, y, train, val, evaluate, kind):
    """Select regularization within the fold. Each sibling uses the same base features."""
    base = standardize(base, train)
    if news is None:
        designs = [(0.0, base)]
    else:
        extra = np.clip(standardize(news, train), -8, 8)
        designs = [(w, np.column_stack((base, w * extra))) for w in (0.12, 0.35)]
    best = None
    fit_on = train[y[train] != 0] if kind == "direction" else train
    for weight, x in designs:
        for a in ALPHAS:
            penalty = a * len(train) / 100
            if kind == "direction":
                model = LogisticRegression(C=1 / penalty, solver="lbfgs")
                model.fit(x[fit_on], y[fit_on] > 0)
                predict = model.decision_function
                validation = predict(x[val])
                loss = -directional_accuracy(y[val], validation)
            else:
                model = Ridge(alpha=penalty, solver="lsqr")
                model.fit(x[fit_on], y[fit_on])
                predict = model.predict
                validation = predict(x[val])
                loss = np.mean((y[val] - validation) ** 2)
            if best is None or loss < best[0]:
                best = loss, a, weight, validation, predict(x[evaluate])
    return best[1:]


def shuffle_stocks(bank, features):
    """Match date and availability while breaking the headline-to-company relation."""
    result = np.empty_like(features)
    for _, indices in pd.Series(np.arange(len(features))).groupby(bank.t_idx, sort=False):
        i = indices.to_numpy()
        result[i] = features[np.roll(i, len(i) // 2)]
    return result


def paired_daily(pred, ref):
    frame = pred[["fold", "date", "y", "prediction"]].copy()
    keys = ["fold", "date", "stock"]
    if not np.array_equal(pred[keys].to_numpy(), ref[keys].to_numpy()):
        raise ValueError("Paired rows differ")
    y, p, q = frame["y"].to_numpy(), frame["prediction"].to_numpy(), ref["prediction"].to_numpy()
    frame["direction_gain"] = ((np.sign(p) == np.sign(y)).astype(float) -
                                (np.sign(q) == np.sign(y))) * (y != 0)
    frame["mse_gain"] = (y - q) ** 2 - (y - p) ** 2
    frame["ref_sse"] = (y - q) ** 2
    frame["nz"] = (y != 0).astype(int)
    return frame.groupby(["fold", "date"])[["direction_gain", "mse_gain", "ref_sse", "nz"]].sum()


def bootstrap(daily, block=5, repetitions=4000):
    """Circular weekday-block bootstrap stratified by the original test fold."""
    rng = np.random.default_rng(40)
    total = np.zeros((repetitions, daily.shape[1]))
    for _, segment in daily.groupby(level="fold", sort=False):
        values = segment.to_numpy()
        n = len(values)
        starts = rng.integers(0, n, size=(repetitions, (n + block - 1) // block))
        indices = (starts[:, :, None] + np.arange(block)).reshape(repetitions, -1)[:, :n] % n
        total += values[indices].sum(1)
    da = np.quantile(100 * total[:, 0] / total[:, 3], [0.025, 0.975])
    mse = np.quantile(100 * total[:, 1] / total[:, 2], [0.025, 0.975])
    return da, mse


def prediction_frame(bank, ids, name, kind, fold, prediction):
    return pd.DataFrame({"variant": name, "kind": kind, "fold": fold,
                         "date": bank.dates[ids], "stock": bank.stocks[ids],
                         "y": bank.y[ids].astype(float), "prediction": prediction})


def make_designs(bank, price, preopen, close, opening):
    own, peer, market = (opening[k] for k in ("own", "peer", "market"))
    return {
        "close_base": (price, None),
        "close_news": (price, close["own"]),
        "open_cash_base": (price, None),
        "open_cash_news": (price, own),
        "open_base": (preopen, None),
        "open_activity": (preopen, np.column_stack((own[:, :2], market[:, :2]))),
        "open_own": (preopen, own),
        "open_own_market": (preopen, np.column_stack((own, market))),
        "open_own_peer": (preopen, np.column_stack((own, peer))),
        "open_all": (preopen, np.column_stack((own, peer, market))),
        "open_shuffled_own": (preopen, shuffle_stocks(bank, own)),
    }


def run(bank, evaluation, designs):
    y = bank.y.astype(float)
    rows, predictions = [], []
    for fold in evaluation["folds"]:
        split = fold_split(bank, fold, evaluation["val_months"])
        tr, va, te = (split[key] for key in ("train", "val", "test"))
        print("Fold", fold["name"], flush=True)
        for name, (base, news) in designs.items():
            for kind in ("direction", "return"):
                a, weight, vp, tp = fit_pair(base, news, y, tr, va, te, kind)
                for label, ids, p in (("val", va, vp), ("test", te, tp)):
                    metrics = score(bank, ids, p) if kind == "return" else {
                        "n": len(ids), "da_pct": 100 * directional_accuracy(y[ids], p),
                    }
                    rows.append({"variant": name, "kind": kind, "fold": fold["name"],
                                 "split": label, "penalty_per_100": a, "news_scale": weight, **metrics})
                predictions.append(prediction_frame(bank, te, name, kind, fold["name"], tp))
    preds = pd.concat(predictions, ignore_index=True)
    report = pd.DataFrame(rows)
    output = []
    for (name, kind), pred in preds.groupby(["variant", "kind"], sort=False):
        group = report.query("variant == @name and kind == @kind")
        val = group.query("split == 'val'")
        test = group.query("split == 'test'")
        baseline = ("close_base" if name.startswith("close_") else
                    "open_cash_base" if name.startswith("open_cash_") else "open_base")
        reference = preds.query("variant == @baseline and kind == @kind")
        daily = paired_daily(pred, reference)
        ci_da, ci_mse = bootstrap(daily)
        gain, mse_gain, ref_sse, nz = daily.sum()
        output.append({
            "variant": name, "kind": kind, "n": len(pred),
            "val_da_pct": val["da_pct"].mean(),
            "val_mse_ratio_pct": val["mse_ratio_pct"].mean(),
            "test_da_pct": 100 * directional_accuracy(pred["y"].to_numpy(), pred["prediction"].to_numpy()),
            "test_mse_x1e4": np.average(test["mse_x1e4"], weights=test["n"]) if kind == "return" else np.nan,
            "da_gain_pp": 100 * gain / nz, "da_ci_lo": ci_da[0], "da_ci_hi": ci_da[1],
            "mse_gain_pct": 100 * mse_gain / ref_sse if kind == "return" else np.nan,
            "mse_ci_lo": ci_mse[0] if kind == "return" else np.nan,
            "mse_ci_hi": ci_mse[1] if kind == "return" else np.nan,
        })
    return report, pd.DataFrame(output), preds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--representations", type=Path,
                        help="Optional FinBERT cache with title CSV order and headline vectors")
    args = parser.parse_args()
    cfg, bank, price = local_inputs()
    raw = resolve(cfg, "raw")
    news, universe, titles = tagged_news(raw)
    vectors = lexicon(titles)
    if args.representations:
        cache = np.load(args.representations)
        if not np.array_equal(cache["titles"], titles.astype(str).to_numpy()):
            raise ValueError("FinBERT headline order differs")
        vectors = np.column_stack((vectors, cache["vectors"].astype(np.float32)))
    print("Headline features", vectors.shape, flush=True)
    closing = build_features(bank, news, universe, vectors, "close", use_peers=False)
    opening = build_features(bank, news, universe, vectors, "next_open")
    preopen = price_controls(bank, price, args.public)
    designs = make_designs(bank, price, preopen, closing, opening)
    report, totals, predictions = run(bank, cfg["evaluation"], designs)
    args.out.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.out / "folds.csv", index=False, float_format="%.8g")
    totals.to_csv(args.out / "pooled.csv", index=False, float_format="%.8g")
    predictions.to_csv(args.scratch / "predictions.csv.gz", index=False)
    print(totals.round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()

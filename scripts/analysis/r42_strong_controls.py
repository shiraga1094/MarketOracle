"""Test headlines against r39's strongest return baseline and a stricter news clock."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from r37_local_ridge import fold_split, local_inputs, score
from r40_news_ablation import (
    bootstrap, fit_pair, paired_daily, prediction_frame, preopen_signals, shuffle_stocks,
)
from r40_news_features import build_features, lexicon, tagged_news
from marketoracle.config import resolve
from marketoracle.metrics import directional_accuracy


def full_r39_controls(bank, price, public):
    signals = preopen_signals(bank, public)
    night = signals["night"].fillna(0).to_numpy()
    opening = signals["open"].fillna(signals["night"]).fillna(0).to_numpy()
    stocks = pd.get_dummies(bank.stocks).to_numpy(dtype=float)
    return np.column_stack((price, opening, opening - night, signals["nasdaq"].fillna(0),
                            signals["open"].isna(), stocks * opening[:, None]))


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
    terms = lexicon(titles)
    vectors = np.column_stack((terms, cache["vectors"].astype(np.float32)))
    actual = build_features(bank, news, universe, vectors, "next_open")
    early = build_features(bank, news, universe, vectors, "next_open",
                           use_peers=False, open_time="08:45")
    own, peer = actual["own"], actual["peer"]
    # 2 activity columns, lexical features, then 3 tone probabilities.
    lexical_end = 2 + terms.shape[1]
    sentiment_end = lexical_end + 3
    options = {
        "strong_base": None,
        "activity": own[:, :2],
        "own_lexical": np.column_stack((own[:, :lexical_end], own[:, -1])),
        "own_tone": np.column_stack((own[:, :sentiment_end], own[:, -1])),
        "own_finbert": own,
        "own_tone_0845": np.column_stack((early["own"][:, :sentiment_end], early["own"][:, -1])),
        "own_peer_tone": np.column_stack((own[:, :sentiment_end], own[:, -1],
                                         peer[:, :sentiment_end], peer[:, -1])),
        "shuffled_tone": shuffle_stocks(bank, np.column_stack((own[:, :sentiment_end], own[:, -1]))),
        "market_tone": actual["market"][:, :sentiment_end],
    }
    base = full_r39_controls(bank, price, args.public)
    y = bank.y.astype(float)
    rows, predictions = [], []
    for fold in cfg["evaluation"]["folds"]:
        split = fold_split(bank, fold, cfg["evaluation"]["val_months"])
        tr, va, te = (split[k] for k in ("train", "val", "test"))
        for name, features in options.items():
            a, w, vp, tp = fit_pair(base, features, y, tr, va, te, "return")
            for kind, idx, pred in (("val", va, vp), ("test", te, tp)):
                rows.append({"variant": name, "fold": fold["name"], "split": kind,
                             "alpha_per_100": a, "news_scale": w, **score(bank, idx, pred)})
            predictions.append(prediction_frame(bank, te, name, "return", fold["name"], tp))
        print("Fold", fold["name"], flush=True)
    results = pd.DataFrame(rows)
    predictions = pd.concat(predictions, ignore_index=True)
    output = []
    for name, pred in predictions.groupby("variant", sort=False):
        references = ("strong_base",)
        if name == "own_tone":
            references += ("activity", "shuffled_tone")
        for baseline in references:
            ref = predictions.query("variant == @baseline")
            daily = paired_daily(pred, ref)
            gain, mse_gain, ref_sse, nz = daily.sum()
            da_ci, mse_ci = bootstrap(daily)
            validation = results.query("variant == @name and split == 'val'")
            output.append({
                "variant": name, "reference": baseline, "n": len(pred),
                "val_mse_ratio_pct": validation["mse_ratio_pct"].mean(),
                "mse_x1e4": np.mean((pred["y"] - pred["prediction"]) ** 2) * 1e4,
                "mse_gain_pct": 100 * mse_gain / ref_sse, "mse_ci_lo": mse_ci[0], "mse_ci_hi": mse_ci[1],
                "da_pct": 100 * directional_accuracy(pred["y"].to_numpy(), pred["prediction"].to_numpy()),
                "da_gain_pp": 100 * gain / nz, "da_ci_lo": da_ci[0], "da_ci_hi": da_ci[1],
            })
    args.out.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out / "folds.csv", index=False, float_format="%.8g")
    totals = pd.DataFrame(output)
    totals.to_csv(args.out / "pooled.csv", index=False, float_format="%.8g")
    predictions.to_csv(args.scratch / "predictions.csv.gz", index=False)
    print(totals.round(5).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()

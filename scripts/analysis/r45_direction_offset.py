"""Keep r39 direction logits fixed and estimate a news-only probability correction."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from r37_local_ridge import ALPHAS, fold_split, local_inputs
from r40_news_ablation import bootstrap, paired_daily, prediction_frame, price_controls, shuffle_stocks, standardize
from r40_news_features import build_features, lexicon, tagged_news
from marketoracle.config import resolve
from marketoracle.metrics import directional_accuracy


def base_logits(x, y, train, validation):
    features = standardize(x, train)
    active = train[y[train] != 0]
    models = [LogisticRegression(C=100 / (a * len(train)), solver="lbfgs").fit(
        features[active], y[active] > 0,
    ) for a in ALPHAS]
    best = max(models, key=lambda model: directional_accuracy(
        y[validation], model.decision_function(features[validation]),
    ))
    return best.decision_function(features)


def offset_fit(features, target, base, penalty):
    def loss(w):
        z = base + features @ w
        value = np.mean(np.logaddexp(0, z) - target * z) + penalty * (w @ w) / 2
        derivative = features.T @ (expit(z) - target) / len(z) + penalty * w
        return value, derivative
    result = minimize(loss, np.zeros(features.shape[1]), method="L-BFGS-B", jac=True)
    if not result.success:
        raise RuntimeError(f"Direction offset optimization failed: {result.message}")
    return result.x


def news_logits(extra, y, baseline, train, val):
    active = train[y[train] != 0]
    # Do not center. A missing headline contributes a zero correction.
    features = np.clip(extra / np.maximum(extra[active].std(0), 1e-8), -8, 8)
    best = None
    for penalty in (0.05, 0.2, 0.8, 3.2):
        coef = offset_fit(features[active], (y[active] > 0).astype(float),
                          baseline[active], penalty)
        candidate = baseline + features @ coef
        accuracy = directional_accuracy(y[val], candidate[val])
        if best is None or accuracy > best[0]:
            best = accuracy, penalty, candidate
    return best[1:]


def scores(y, z):
    take = y != 0
    truth = (y[take] > 0).astype(float)
    active = z[take]
    return {
        "da_pct": 100 * directional_accuracy(y, z),
        "logloss": np.mean(np.logaddexp(0, active) - truth * active),
        "brier": np.mean((truth - expit(active)) ** 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--emb", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg, bank, price = local_inputs()
    news, universe, titles = tagged_news(resolve(cfg, "raw"))
    cache = np.load(args.emb)
    if not np.array_equal(cache["titles"], titles.to_numpy(dtype=str)):
        raise ValueError("Inconsistent cached titles")
    terms = lexicon(titles)
    text = np.column_stack((terms, cache["vectors"].astype(np.float32)))
    own = build_features(bank, news, universe, text, "next_open", use_peers=False)["own"]
    tone = np.column_stack((own[:, :2 + terms.shape[1] + 3], own[:, -1]))
    preopen = price_controls(bank, price, args.public)
    y = bank.y.astype(float)
    outputs, preds = [], []
    for fold in cfg["evaluation"]["folds"]:
        sp = fold_split(bank, fold, cfg["evaluation"]["val_months"])
        tr, va, te = (sp[k] for k in ("train", "val", "test"))
        baseline = base_logits(preopen, y, tr, va)
        # Focus on near-margin decisions, declared before looking at outcomes.
        gate = np.abs(baseline) <= np.log(0.60 / 0.40)
        variants = {
            "base": None, "activity": tone[:, :2], "tone": tone, "finbert": own,
            "tone_near_margin": tone * gate[:, None], "shuffled": shuffle_stocks(bank, tone),
        }
        for name, features in variants.items():
            penalty, logits = news_logits(features, y, baseline, tr, va) if features is not None else (0, baseline)
            for split, ids in (("val", va), ("test", te)):
                outputs.append({"variant": name, "fold": fold["name"], "split": split,
                                "n": len(ids), "penalty": penalty, **scores(y[ids], logits[ids])})
            preds.append(prediction_frame(bank, te, name, "direction", fold["name"], logits[te]))
        print("Fold", fold["name"], flush=True)
    predictions = pd.concat(preds, ignore_index=True)
    ref = predictions.query("variant == 'base'")
    table = pd.DataFrame(outputs)
    totals = []
    for name, pred in predictions.groupby("variant", sort=False):
        daily = paired_daily(pred, ref)
        da_ci, _ = bootstrap(daily)
        y_ = pred["y"].to_numpy()
        p, q = pred["prediction"].to_numpy(), ref["prediction"].to_numpy()
        fit = scores(y_, p)
        baseline_fit = scores(y_, q)
        val = table.query("variant == @name and split == 'val'")
        totals.append({"variant": name, "n": len(pred), "val_da_pct": val["da_pct"].mean(),
                       **fit, "da_gain_pp": fit["da_pct"] - baseline_fit["da_pct"],
                       "da_ci_lo": da_ci[0], "da_ci_hi": da_ci[1],
                       "logloss_gain_pct": 100 * (1 - fit["logloss"] / baseline_fit["logloss"]),
                       "brier_gain_pct": 100 * (1 - fit["brier"] / baseline_fit["brier"])})
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "folds.csv", index=False, float_format="%.8g")
    total = pd.DataFrame(totals)
    total.to_csv(args.out / "pooled.csv", index=False, float_format="%.8g")
    print(total.round(5).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()

"""Train matched news ablations separately on opening gaps and open-to-close returns."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from r37_local_ridge import fold_split, local_inputs
from r40_news_ablation import bootstrap, fit_pair, paired_daily, prediction_frame, shuffle_stocks
from r40_news_features import build_features, lexicon, tagged_news
from r41_stock_specific import daily_rank
from r42_strong_controls import full_r39_controls
from r46_gap_diagnostics import official_candles
from marketoracle.config import resolve
from marketoracle.metrics import directional_accuracy


def cash_returns(bank, sources):
    panels = []
    calendar = pd.Series(bank.panel.dates[1:], index=bank.panel.dates[:-1])
    for source in sources:
        plan = pd.read_csv(source / "schedule.csv", parse_dates=["date", "target"])
        if not np.array_equal(plan["target"].to_numpy(), calendar.reindex(plan["date"]).to_numpy()):
            raise ValueError("Cash open dates do not align with MarketOracle's target calendar")
        panels.append(official_candles(source, plan))
    ticks = pd.concat(panels, ignore_index=True).set_index(["date", "stock"])
    sample = ticks.reindex(pd.MultiIndex.from_arrays((bank.dates, bank.stocks)))
    valid = sample["open"].notna() & sample["close"].notna()
    on_disk = sample.loc[valid, "close"].to_numpy()
    np.testing.assert_allclose(on_disk, bank.close_t1[valid.to_numpy()], rtol=1e-6)
    intra = np.log(sample["close"] / sample["open"]).to_numpy()
    return {"gap": bank.y.astype(float) - intra, "intraday": intra}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public", type=Path, required=True)
    p.add_argument("--training-cash", type=Path, required=True)
    p.add_argument("--test-cash", type=Path, required=True)
    p.add_argument("--emb", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cfg, bank, price = local_inputs()
    targets = cash_returns(bank, (args.training_cash, args.test_cash))
    news, universe, titles = tagged_news(resolve(cfg, "raw"))
    cache = np.load(args.emb)
    if not np.array_equal(cache["titles"], titles.to_numpy(dtype=str)):
        raise ValueError("Inconsistent cached titles")
    vectors = np.column_stack((lexicon(titles), cache["vectors"].astype(np.float32)))
    own = build_features(bank, news, universe, vectors, "next_open", use_peers=False)["own"]
    design = full_r39_controls(bank, price, args.public)
    choices = {"base": None, "news": own, "shuffled": shuffle_stocks(bank, own)}
    summaries, predictions = [], []
    for fold in cfg["evaluation"]["folds"]:
        parts = fold_split(bank, fold, cfg["evaluation"]["val_months"])
        for target, y in targets.items():
            tr, va, te = (parts[k][np.isfinite(y[parts[k]])] for k in ("train", "val", "test"))
            for variant, text in choices.items():
                a, w, vp, tp = fit_pair(design, text, y, tr, va, te, "return")
                row = prediction_frame(bank, te, variant, target, fold["name"], tp).assign(y=y[te])
                predictions.append(row)
                summaries.append({
                    "target": target, "variant": variant, "fold": fold["name"],
                    "n_train": len(tr), "n_val": len(va), "n_test": len(te),
                    "test_days": len(np.unique(bank.t_idx[te])), "alpha_per_100": a, "news_scale": w,
                    "val_mse_x1e4": np.mean((y[va] - vp) ** 2) * 1e4,
                    "test_mse_x1e4": np.mean((y[te] - tp) ** 2) * 1e4,
                    "test_da_pct": 100 * directional_accuracy(y[te], tp),
                    "test_ic": daily_rank(row).mean(),
                })
        print("Fold", fold["name"], flush=True)
    predictions = pd.concat(predictions, ignore_index=True)
    totals = []
    for (target, variant), pred in predictions.groupby(["kind", "variant"], sort=False):
        ref = predictions.query("kind == @target and variant == 'base'")
        day = paired_daily(pred, ref)
        da_ci, mse_ci = bootstrap(day, block=3)
        gain, mse_gain, ref_sse, nz = day.sum()
        ic = daily_rank(pred.reset_index(drop=True))
        delta_ic = (ic - daily_rank(ref.reset_index(drop=True))).dropna()
        frame = pd.DataFrame({"direction_gain": delta_ic, "mse_gain": 0, "ref_sse": 1, "nz": 1})
        ic_ci, _ = bootstrap(frame, block=3)
        totals.append({
            "target": target, "variant": variant, "n": len(pred), "days": pred["date"].nunique(),
            "mse_x1e4": np.mean((pred["y"] - pred["prediction"]) ** 2) * 1e4,
            "mse_gain_pct": 100 * mse_gain / ref_sse, "mse_ci_lo": mse_ci[0], "mse_ci_hi": mse_ci[1],
            "da_pct": 100 * directional_accuracy(pred["y"].to_numpy(), pred["prediction"].to_numpy()),
            "da_gain_pp": 100 * gain / nz, "da_ci_lo": da_ci[0], "da_ci_hi": da_ci[1],
            "rank_ic": ic.mean(), "ic_gain": delta_ic.mean(), "ic_ci_lo": ic_ci[0] / 100, "ic_ci_hi": ic_ci[1] / 100,
        })
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(args.out / "folds.csv", index=False, float_format="%.8g")
    result = pd.DataFrame(totals)
    result.to_csv(args.out / "pooled.csv", index=False, float_format="%.8g")
    print(result.round(5).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()

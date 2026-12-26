"""Search for settings that improve performance, using the VALIDATION periods only.

Every candidate is trained on all walk-forward folds x backbones x seeds; the score is the
validation MSE relative to the naive forecast (val_mse / val_mse_naive, < 1 = beats random walk),
averaged over folds. Test-period metrics are not printed or saved here, so the choice can not be
tuned on the test set. Afterwards evaluate the chosen setting once with run_experiments.py.

    python scripts/tune.py                         # all candidates
    python scripts/tune.py --only base calibrate   # some candidates
"""
import argparse
import re

import _common  # noqa: F401
import pandas as pd
import yaml

from marketoracle.config import load_config, resolve, with_overrides
from marketoracle.pipeline import load_bank, news_features_for
from marketoracle.train import train_fold

CANDIDATES = {
    "base": {},
    "calibrate": {"train.calibrate": True},
    "huber": {"train.loss": "huber"},
    "huber+calibrate": {"train.loss": "huber", "train.calibrate": True},
    "small_model": {"model.d_model": 64, "model.num_layers": 1},
    "strong_reg": {"model.dropout": 0.4, "train.weight_decay": 1e-2},
    "low_lr": {"train.lr": 1e-4},
    "ohl_weight0": {"train.ohl_weight": 0.0},
    "ohl_weight3": {"train.ohl_weight": 3.0},
    "news_k20": {"data.max_news": 20},
    "news_3days": {"data.news_days": 3},
    "market_news": {"data.include_market_news": True},
    "window10": {"data.window": 10},
}

ap = argparse.ArgumentParser()
ap.add_argument("--config")
ap.add_argument("--only", nargs="+")
ap.add_argument("--variants", nargs="+", default=["price", "news"])
ap.add_argument("--backbones", nargs="+", default=["lstm", "transformer"])
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--extra", nargs="*", default=[], help="name:key=value,key=value extra candidates")
args = ap.parse_args()

cands = {k: v for k, v in CANDIDATES.items() if not args.only or k in args.only}
for e in args.extra:
    name, _, kv = e.partition(":")
    parts = re.split(r",(?![^\[]*\])", kv)  # commas inside [..] lists belong to the value
    cands[name] = {k: yaml.safe_load(v) for k, v in (x.split("=", 1) for x in parts)}

base = load_config(args.config)
out_dir = resolve(base, "results") / "tuning"
out_dir.mkdir(parents=True, exist_ok=True)
log = out_dir / "tuning_runs.csv"
done = pd.read_csv(log) if log.exists() else pd.DataFrame()

NEWS_ONLY = {"data.max_news", "data.news_days", "data.include_market_news", "train.aux_weight", "model.tone_features", "model.fusion", "model.news_bottleneck", "finbert.text", "finbert.max_length"}

for name, ov in cands.items():
    for variant in args.variants:
        if variant == "price" and ov and set(ov) <= NEWS_ONLY:
            continue  # setting only affects the news branch
        for b in args.backbones:
            for seed in args.seeds:
                if not done.empty and ((done.candidate == name) & (done.variant == variant) & (done.backbone == b)
                                       & (done.seed == seed)).sum() == len(base["evaluation"]["folds"]):
                    continue
                cfg = with_overrides(base, **ov, **{"model.backbone": b, "train.seed": seed,
                                                    "model.use_news": variant == "news"})
                bank = load_bank(cfg, verbose=False)
                feats = news_features_for(cfg)
                rows = []
                for fold in cfg["evaluation"]["folds"]:
                    m = train_fold(cfg, bank, feats, fold, verbose=False)["metrics"]
                    rows.append({"candidate": name, "variant": variant, "backbone": b, "seed": seed,
                                 "fold": fold["name"], "val_mse": m["val_mse"], "val_mse_naive": m["val_mse_naive"],
                                 "val_da": m["val_da"], "val_ic": m.get("val_ic"), "best_epoch": m["best_epoch"]})
                done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
                done.to_csv(log, index=False)
                r = pd.DataFrame(rows)
                print(f"{name:16s} {variant:5s} {b:11s} s{seed}: val MSE/naive "
                      f"{(r.val_mse / r.val_mse_naive).mean():.4f}  val DA {r.val_da.mean():.4f}  val IC {r.val_ic.mean():.4f}",
                      flush=True)

d = done[done.candidate.isin(cands)].copy()
d["ratio"] = d.val_mse / d.val_mse_naive
summary = (d.groupby(["candidate", "variant", "backbone"])
           .agg(val_mse_over_naive=("ratio", "mean"), val_da=("val_da", "mean"), best_epoch=("best_epoch", "mean"),
                folds_beating_naive=("ratio", lambda x: int((x.groupby(d.loc[x.index, "fold"]).mean() < 1).sum())))
           .reset_index().sort_values(["variant", "backbone", "val_mse_over_naive"]))
summary.to_csv(out_dir / "tuning_summary.csv", index=False)
with pd.option_context("display.width", 200):
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

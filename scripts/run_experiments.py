"""Walk-forward experiment grid: baselines + {price-only, news} x {LSTM, Transformer} x folds x seeds.

    python scripts/run_experiments.py                         # main comparison, 3 seeds
    python scripts/run_experiments.py --ablations             # + sentiment-score and un-timed news variants
    python scripts/run_experiments.py --backbones lstm --seeds 0 --folds 2025H1

Finished runs are skipped, so the script can be resumed. Results:
results/runs/<variant>_<backbone>/s<seed>/<fold>/{predictions.csv,metrics.json,...}
and the collected table results/metrics_all.csv.
"""
import argparse
import json

import _common  # noqa: F401
import pandas as pd

from marketoracle.baselines import BASELINES, run_baseline
from marketoracle.config import load_config, resolve, with_overrides
from marketoracle.pipeline import load_bank, news_features_for
from marketoracle.train import train_fold

VARIANTS = {
    # name: config overrides
    "price": {"model.use_news": False},
    "news": {"model.use_news": True, "model.news_input": "finbert",
             "model.news_time_encoding": True, "model.causal_news": True},
}
ABLATIONS = {
    # news reduced to FinBERT's positive/neutral/negative score (Suriya 2023 style)
    "sentiment": {"model.use_news": True, "model.news_input": "sentiment",
                  "model.news_time_encoding": True, "model.causal_news": True},
    # same headlines, but not organised in time (no age embedding, every day sees the whole week)
    "news_untimed": {"model.use_news": True, "model.news_input": "finbert",
                     "model.news_time_encoding": False, "model.causal_news": False},
}

CONTROLS = {
    # price-only network + the daily tone features the news models get (separates tone from the news branch)
    "price_tone": {"model.use_news": False, "model.tone_for_price": True},
}

ap = argparse.ArgumentParser()
ap.add_argument("--config")
ap.add_argument("--backbones", nargs="+", default=["lstm", "transformer"])
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--folds", nargs="+", help="subset of fold names")
ap.add_argument("--variants", nargs="+", help="subset of variant names")
ap.add_argument("--ablations", action="store_true")
ap.add_argument("--force", action="store_true", help="re-run finished runs")
ap.add_argument("--no-baselines", action="store_true", help="skip naive / mean / ridge baselines")
ap.add_argument("overrides", nargs="*")
args = ap.parse_args()

base = load_config(args.config, args.overrides)
variants = dict(VARIANTS, **(ABLATIONS if args.ablations else {}))
if args.variants:
    variants = {k: v for k, v in {**VARIANTS, **ABLATIONS, **CONTROLS}.items() if k in args.variants}
folds = [f for f in base["evaluation"]["folds"] if not args.folds or f["name"] in args.folds]
results = resolve(base, "results")
bank = load_bank(base)
feat_cache = {}

if not args.no_baselines:
    for kind in BASELINES:
        for fold in folds:
            out = results / "runs" / f"{kind}_baseline" / "s0" / fold["name"]
            if (out / "metrics.json").exists() and not args.force:
                continue
            run_baseline(kind, base, bank, fold, out_dir=out)

for vname, ov in variants.items():
    for backbone in args.backbones:
        for seed in args.seeds:
            cfg = with_overrides(base, **ov, **{"model.backbone": backbone, "train.seed": seed})
            key = (cfg["model"]["use_news"], cfg["model"].get("news_input"))
            if key not in feat_cache:
                feat_cache[key] = news_features_for(cfg)
            for fold in folds:
                out = results / "runs" / f"{vname}_{backbone}" / f"s{seed}" / fold["name"]
                if (out / "metrics.json").exists() and not args.force:
                    continue
                print(f"{vname:13s} {backbone:11s} seed={seed}", flush=True)
                train_fold(cfg, bank, feat_cache[key], fold, out_dir=out)

rows = []
for mf in sorted((results / "runs").glob("*/s*/*/metrics.json")):
    vb, seed = mf.parts[-4], int(mf.parts[-3][1:])
    variant, backbone = vb.rsplit("_", 1)
    rows.append({"variant": variant, "backbone": backbone, "seed": seed, **json.loads(mf.read_text())})
table = pd.DataFrame(rows)
table.to_csv(results / "metrics_all.csv", index=False)
print(f"{len(table)} runs -> {results / 'metrics_all.csv'}")

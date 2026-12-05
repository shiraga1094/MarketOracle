"""Train and evaluate one model on one walk-forward fold.

    python scripts/train.py --fold 2025H1                              # news model, LSTM
    python scripts/train.py --fold 2025H1 model.use_news=false         # price-only baseline
    python scripts/train.py --fold 2025H1 model.backbone=transformer
"""
import argparse
from pathlib import Path

import _common  # noqa: F401

from marketoracle.config import load_config, resolve
from marketoracle.pipeline import load_bank, news_features_for
from marketoracle.train import train_fold

ap = argparse.ArgumentParser()
ap.add_argument("--config")
ap.add_argument("--fold", required=True, help="fold name from evaluation.folds, e.g. 2025H1")
ap.add_argument("--out", help="output directory (default runs/<variant>/<fold>)")
ap.add_argument("overrides", nargs="*")
args = ap.parse_args()

cfg = load_config(args.config, args.overrides)
fold = next(f for f in cfg["evaluation"]["folds"] if f["name"] == args.fold)
bank = load_bank(cfg)
variant = f"{cfg['model']['backbone']}_{'news' if cfg['model']['use_news'] else 'price'}_s{cfg['train']['seed']}"
out = Path(args.out) if args.out else resolve(cfg, "runs") / variant / fold["name"]
res = train_fold(cfg, bank, news_features_for(cfg), fold, out_dir=out)
print(f"saved to {out}")

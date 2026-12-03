"""Build processed artifacts: price panel source, TAIEX, cleaned news, FinBERT embeddings.

    python scripts/prepare_data.py                       # yfinance prices + FinBERT encoding
    python scripts/prepare_data.py data.price_source=local --no-encode
"""
import argparse

import _common  # noqa: F401

from marketoracle.config import load_config
from marketoracle.pipeline import load_bank, prepare

ap = argparse.ArgumentParser()
ap.add_argument("--config")
ap.add_argument("--no-encode", action="store_true", help="skip FinBERT encoding")
ap.add_argument("overrides", nargs="*", help="a.b=value config overrides")
args = ap.parse_args()

cfg = load_config(args.config, args.overrides)
prepare(cfg, encode=not args.no_encode)
load_bank(cfg)

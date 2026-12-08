"""Encode the SAME headline list as r00 with the encoder of this config (no other prepare step).

The headline list is r00's processed/news.pkl: text i = i-th unique cleaned title, exactly the order
prepare() used to assign text_id, so the new embedding rows line up with the unchanged sample bank.
Writes <processed>/{emb_name}.npy and {emb_name}_tone.npy, then the marker <processed>/ENCODED.

    python scripts/encode_news.py --config configs/r03.yaml
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from marketoracle.config import load_config, resolve  # noqa: E402
from marketoracle.data.embed import encode_texts  # noqa: E402
from marketoracle.pipeline import _emb_name  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--min-free-gib", type=float, default=6.0, help="refuse to start with less free GPU memory")
args = ap.parse_args()
cfg = load_config(args.config)
proc = resolve(cfg, "processed")
news = pd.read_pickle(proc / "news.pkl")                 # symlink to r00's file (read only)
texts = pd.Index(news["title"].unique())
assert (texts.get_indexer(news["title"]) == news["text_id"].to_numpy()).all(), "text_id order differs from r00"
print(f"{len(news)} items, {len(texts)} unique headlines, last {news['ts'].max()}")

import torch  # noqa: E402
free = torch.cuda.mem_get_info()[0] / 2**30
print(f"free GPU memory {free:.2f} GiB (need >= {args.min_free_gib})")
if free < args.min_free_gib:
    sys.exit(3)
fb = cfg["finbert"]
t0 = time.time()
emb, tone = encode_texts(list(texts), fb["model"], fb["max_length"], fb["batch_size"], fb["pooling"])
assert emb.shape[0] == len(texts) and np.isfinite(emb).all(), "non-finite embeddings"
name = _emb_name(cfg)
for suffix, arr in [("", emb), ("_tone", tone)]:   # write to a temp name, then rename: no partial file
    tmp = proc / f"{name}{suffix}.tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, proc / f"{name}{suffix}.npy")
(proc / "ENCODED").write_text(f"{name} {emb.shape} {time.time() - t0:.0f}s\n")
print(f"embeddings {emb.shape} {emb.dtype} -> {proc / name}.npy  ({time.time() - t0:.0f}s)")

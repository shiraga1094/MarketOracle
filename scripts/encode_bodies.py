"""Encode "headline + article body" with the frozen FinBERT (finbert.text=title_body).

Needs data/raw/bodies/bodies.jsonl from scripts/fetch_bodies.py. Every unique headline (text_id,
same order as the headline embeddings) gets the FinBERT vector of "headline。body" truncated to
``--max-length`` tokens when a body of at least 100 characters was fetched for one of its links;
otherwise the headline vector is copied. Writes
data/processed/news_emb_<model>_<pooling>_<max-length>_body{.npy,_tone.npy,_has_body.npy}.

    python scripts/encode_bodies.py --max-length 256
"""
import argparse
import json

import _common  # noqa: F401
import numpy as np
import pandas as pd

from marketoracle.config import load_config, resolve, with_overrides
from marketoracle.data.embed import encode_texts
from marketoracle.data.news import clean_title
from marketoracle.pipeline import _emb_name

ap = argparse.ArgumentParser()
ap.add_argument("--config")
ap.add_argument("--max-length", type=int, default=256)
ap.add_argument("--body-chars", type=int, default=600, help="characters of the body kept before tokenising")
args = ap.parse_args()

cfg = load_config(args.config)
raw, proc = resolve(cfg, "raw"), resolve(cfg, "processed")
bodies_path = raw.parent.parent / "bodies" / "bodies.jsonl"

news = pd.read_pickle(proc / "news.pkl")
titles = news.drop_duplicates("text_id").set_index("text_id").title.sort_index()
assert (titles.index == np.arange(len(titles))).all()

rows = []
with open(bodies_path, encoding="utf-8") as fh:
    for line in fh:
        r = json.loads(line)
        if len(r.get("text") or "") >= 100:
            rows.append((r["link"], r["text"]))
bodies = pd.DataFrame(rows, columns=["link", "body"]).drop_duplicates("link")

frames = []
for f in sorted((raw / "news").glob("*.csv")):
    d = pd.read_csv(f, dtype=str, usecols=["link", "source", "title"]).dropna(subset=["link", "title"])
    d["title"] = [clean_title(t, s if isinstance(s, str) else "") for t, s in zip(d["title"], d["source"])]
    frames.append(d[["title", "link"]])
links = pd.concat(frames).merge(bodies, on="link")
body_of = links.assign(n=links.body.str.len()).sort_values("n", ascending=False).drop_duplicates("title")
body_of = body_of.set_index("title").body

has = titles.isin(body_of.index).to_numpy()
print(f"{len(titles)} unique headlines, {has.sum()} ({has.mean():.1%}) with a body; "
      f"news items covered: {news.title.isin(body_of.index).mean():.1%}")

base = with_overrides(cfg, **{"finbert.text": "title"})
emb = np.load(proc / f"{_emb_name(base)}.npy").copy()
tone = np.load(proc / f"{_emb_name(base)}_tone.npy").copy()
idx = np.flatnonzero(has)
texts = [titles.iloc[i] + "。" + " ".join(body_of[titles.iloc[i]].split())[: args.body_chars] for i in idx]
fb = cfg["finbert"]
e, t = encode_texts(texts, fb["model"], args.max_length, max(fb["batch_size"] // 4, 32), fb["pooling"])
emb[idx], tone[idx] = e, t

out_cfg = with_overrides(cfg, **{"finbert.text": "title_body", "finbert.max_length": args.max_length})
name = _emb_name(out_cfg)
np.save(proc / f"{name}.npy", emb)
np.save(proc / f"{name}_tone.npy", tone)
np.save(proc / f"{name}_has_body.npy", has)
print(f"saved {proc / name}.npy (+ _tone, _has_body)")

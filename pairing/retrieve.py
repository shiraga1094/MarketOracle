"""Sec 3.3 step 1: candidate company-level articles per stock.
Query = each field of the stock profile (name+industry, products, customers, suppliers, competitors), embedded
with bge-m3 (dense, CLS, L2-normalised). For each calendar date (Taipei, earliest timestamp of the title),
top-N company-level titles of that same date per field. Plus all of the stock's own ticker-tagged titles.
Resumable: one CSV per stock under out/candidates/<tag>/; title embeddings cached per tag.

  python retrieve.py --tag m202610 --stocks 2330,2317,2603
"""
import argparse

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from common import BGE, OUT, load_profiles, wait_gpu

FIELDS = ["products", "customers", "suppliers", "competitors"]
ZH = {"products": "產品", "customers": "客戶", "suppliers": "供應商", "competitors": "競爭者"}


def embed(texts, tok, model, max_length, bs=256):
    vecs = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=max_length, return_tensors="pt").to("cuda")
        with torch.no_grad():
            h = model(**b).last_hidden_state[:, 0]
        vecs.append(torch.nn.functional.normalize(h.float(), dim=-1).cpu().numpy())
    return np.concatenate(vecs)


def queries(p):
    q = {"name": f"{p['name']} {p['stock_id']} {p.get('industry', '')}"}
    for f in FIELDS:
        v = p.get(f) or []
        if v:
            q[f] = f"{p['name']}的{ZH[f]}：" + "、".join(v)
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="classification tag (out/classify/<tag>)")
    ap.add_argument("--stocks", help="comma list; default all profiles")
    ap.add_argument("--topn", type=int, default=10)
    a = ap.parse_args()

    cls = pd.concat([pd.read_csv(f, dtype={"tags": str}, parse_dates=["ts"])
                     for f in sorted((OUT / "classify" / a.tag).glob("chunk_*.csv"))])
    cls["date"] = cls["ts"].dt.normalize()
    comp = cls[cls["level"] == "company"].reset_index(drop=True)
    prof = load_profiles()
    stocks = a.stocks.split(",") if a.stocks else sorted(prof)
    d = OUT / "candidates" / a.tag
    d.mkdir(parents=True, exist_ok=True)

    wait_gpu(3.0)
    tok = AutoTokenizer.from_pretrained(BGE)
    model = AutoModel.from_pretrained(BGE, torch_dtype=torch.float16).cuda().eval()
    ef = d / "title_emb.npy"
    if ef.exists():
        E = np.load(ef)
    else:
        E = embed(comp["title"].tolist(), tok, model, 64)
        np.save(ef, E)
    assert len(E) == len(comp)
    day_rows = dict(comp.groupby("date").indices)

    for s in stocks:
        f = d / f"{s}.csv"
        if f.exists():
            continue
        q = queries(prof[s])
        Q = embed(list(q.values()), tok, model, 128)
        sims = E @ Q.T                                     # [n_company_titles, n_fields]
        rows = []
        for day, idx in day_rows.items():
            for j, field in enumerate(q):
                top = idx[np.argsort(-sims[idx, j], kind="stable")[:a.topn]]
                rows += [(comp.at[i, "text_id"], field, float(sims[i, j])) for i in top]
        ret = pd.DataFrame(rows, columns=["text_id", "field", "score"])
        ret = ret.sort_values("score", ascending=False).groupby("text_id", as_index=False).agg(
            field=("field", lambda x: ",".join(x)), score=("score", "max"))
        tagged = cls[cls["tags"].str.split(",").apply(lambda t: s in t)][["text_id"]].assign(field="tagged", score=np.nan)
        cand = pd.concat([tagged, ret[~ret["text_id"].isin(tagged["text_id"])]], ignore_index=True)
        cand = cand.merge(cls[["text_id", "title", "ts", "level", "sector", "tags"]], on="text_id")
        cand.insert(0, "stock_id", s)
        cand.to_csv(f, index=False)
        print(f"{s}: {len(tagged)} tagged + {len(cand) - len(tagged)} retrieved", flush=True)


if __name__ == "__main__":
    main()

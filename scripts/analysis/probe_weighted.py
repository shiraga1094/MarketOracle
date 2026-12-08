import os
"""Linear probe: how much next-day return information does a headline representation carry?
TRAIN / VALIDATION samples only (the test period of every fold is never touched). No network training.

Per sample (stock, day t): x = mean over its <= K headlines of the past week of the headline vector
(zeros if none) + [has_news, n_news / K]. Ridge regression, per walk-forward fold:
  alpha chosen on the last 20 % of the training days (inner split), refit on the whole training part,
  scored on the fold's validation period:  R2_val = 1 - SSE / sum((y - mean_train(y))^2)   (in %).
Targets: excess = y - TAIEX(t+1) (stock-specific part, what headlines about one stock can explain) and raw y.

Feature sets: "count" (only has_news, n_news), "tone" (FinBERT 3-way probabilities), and one per
--emb NAME=PATH.npy (rows indexed by text_id, i.e. the order of processed/news.pkl unique titles).
Also reports how linearly the FinBERT [CLS] vector predicts FinBERT's own tone (headline level).

    python scripts/probe_news.py --config configs/r00.yaml --emb finbert_cls=<npy> [--emb bge_m3_cls=<npy>] --out probe.md
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from marketoracle.config import load_config  # noqa: E402
from marketoracle.pipeline import load_bank, load_news_features  # noqa: E402
from marketoracle.train import fold_split  # noqa: E402


def market_next(bank):
    """TAIEX log return of day t+1 (used only to build the probe's excess-return target)."""
    return bank.panel.feats[bank.t_idx + 1, bank.s_idx, bank.panel.feat_names.index("mkt_ret1")]

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True, help="a config whose processed dir has the bank + FinBERT tone")
ap.add_argument("--emb", action="append", default=[], help="NAME=PATH.npy")
ap.add_argument("--out", required=True)
ap.add_argument("--halflife", type=float, default=float("inf"), help="days; inf = plain mean, 0 = only headlines of age 0 (last 24h before the cutoff)")
args = ap.parse_args()
torch.set_num_threads(8)
cfg = load_config(args.config)
bank = load_bank(cfg, verbose=False)
_, tone = load_news_features(cfg)                       # FinBERT tone probabilities [N_text, 3]
K = bank.news_ids.shape[1]
ids = torch.as_tensor(bank.news_ids)
valid = (ids >= 0)
cnt = valid.sum(1, keepdim=True).float()
age = torch.as_tensor(bank.news_age).float()
H = args.halflife
wt = (age == 0).float() if H == 0 else (torch.ones_like(age) if H == float("inf") else 0.5 ** (age / H))
wt = wt * valid
wsum = wt.sum(1, keepdim=True)
base = torch.cat([(cnt > 0).float(), cnt / K], 1).numpy().astype(np.float64)


def mean_vec(table: np.ndarray) -> np.ndarray:
    t = torch.as_tensor(np.asarray(table, dtype=np.float32))
    out = torch.zeros(len(ids), t.shape[1])
    for i in range(0, len(ids), 2048):
        g = t[ids[i:i + 2048].clamp(min=0)] * wt[i:i + 2048, :, None]
        out[i:i + 2048] = g.sum(1) / wsum[i:i + 2048].clamp(min=1e-8)
    return out.numpy().astype(np.float64)


sets = {"count": base, "tone": np.concatenate([mean_vec(tone), base], 1)}
for e in args.emb:
    name, _, path = e.partition("=")
    sets[name] = np.concatenate([mean_vec(np.load(path, mmap_mode="r")), base], 1)
y_raw = bank.y.astype(np.float64)
targets = {"excess": y_raw - market_next(bank).astype(np.float64), "raw": y_raw}
ALPHAS = 10.0 ** np.arange(-1, 6)


def ridge_fit(X, y, alpha):
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z = (X - mu) / sd
    ym = y.mean()
    w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - ym))
    return lambda Xn: ((Xn - mu) / sd) @ w + ym


def r2(y, p, ref):
    return (1 - np.sum((y - p) ** 2) / np.sum((y - ref) ** 2)) * 100


rows = []
for f in cfg["evaluation"]["folds"]:
    sp = fold_split(bank, f, cfg["evaluation"]["val_months"])
    tr, va = sp["train"], sp["val"]
    days = np.unique(bank.t_idx[tr])
    cut = days[int(len(days) * 0.8)]
    itr, iva = tr[bank.t_idx[tr] < cut], tr[bank.t_idx[tr] >= cut]
    for tname, y in targets.items():
        for sname, X in sets.items():
            scores = [r2(y[iva], ridge_fit(X[itr], y[itr], a)(X[iva]), y[itr].mean()) for a in ALPHAS]
            a = ALPHAS[int(np.argmax(scores))]
            p = ridge_fit(X[tr], y[tr], a)(X[va])
            rows.append({"fold": f["name"], "target": tname, "features": sname, "alpha": a,
                         "R2_val_%": r2(y[va], p, y[tr].mean())})
d = pd.DataFrame(rows)

lines = ["# Headline-representation probe (train / validation only)", "",
         "R² on each fold's validation period, in %, of a ridge probe from the mean headline vector of the "
         "past week (+ has_news, n_news) to the next-day return; 0 = as good as the training mean.", ""]
for tname in targets:
    t = d[d.target == tname].pivot(index="fold", columns="features", values="R2_val_%")
    t.loc["mean"] = t.mean()
    lines += [f"## target: {tname}", "", "| fold | " + " | ".join(t.columns) + " |", "|---" * (len(t.columns) + 1) + "|"]
    for i, r in t.iterrows():
        lines.append(f"| {i} | " + " | ".join(f"{v:+.3f}" for v in r) + " |")
    for s in [c for c in t.columns if c not in ("count", "tone")]:
        w = int((t.drop("mean")[s] > t.drop("mean")["tone"]).sum())
        lines.append(f"\n- {s} beats tone in {w}/6 folds; beats count-only in "
                     f"{int((t.drop('mean')[s] > t.drop('mean')['count']).sum())}/6")
    lines.append("")

# how much of the FinBERT [CLS] vector is its own tone? (headline level, random 80/20 split)
fin = [e for e in args.emb if e.startswith("finbert")]
if fin:
    E = np.asarray(np.load(fin[0].partition("=")[2], mmap_mode="r"), dtype=np.float64)
    T = np.asarray(tone, dtype=np.float64)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(E))[:60000]
    a_, b_ = idx[:48000], idx[48000:]
    p = ridge_fit(E[a_], T[a_], 1.0)(E[b_])
    r = [r2(T[b_, j], p[:, j], T[a_, j].mean()) for j in range(T.shape[1])]
    ev = np.linalg.eigvalsh(np.cov(E[idx].T))[::-1]
    lines += ["## FinBERT [CLS] vs FinBERT tone (headline level)", "",
              f"- linear R² from [CLS] to the tone probabilities (neutral, positive, negative): "
              + ", ".join(f"{v:.1f} %" for v in r),
              f"- share of [CLS] variance in the top 3 / top 10 principal components: "
              f"{ev[:3].sum() / ev.sum() * 100:.1f} % / {ev[:10].sum() / ev.sum() * 100:.1f} %", ""]
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))

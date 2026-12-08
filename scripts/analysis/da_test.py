import os
# Test DA of 20-seed ensembles: pooled over 2024-2026 and per period; McNemar (normal approx., 1-sided) A vs B.
import glob
import math
import numpy as np
import pandas as pd

E = os.environ.get("PL_EXP", "outputs")
SRC = {"price": (f"{E}/c10_seeds20/results_c10_r10/runs", "price"), "r10": (f"{E}/c10_seeds20/results_c10_r10/runs", "news"),
       "r21": (f"{E}/c22_seeds20/results_r21/runs", "news"), "r22": (f"{E}/c22_seeds20/results_r22/runs", "news"),
       "r25": (f"{E}/c25_seeds20/results_r25/runs", "news")}
FOLDS = ["2024H1", "2024H2", "2025H1", "2025H2", "2026H1", "2026H2"]


def ens(d, v, bb):
    out = []
    for f in FOLDS:
        ps = [pd.read_csv(p, usecols=["date", "stock_id", "y", "yhat"]) for p in sorted(glob.glob(f"{d}/{v}_{bb}/s*/{f}/predictions.csv"))]
        assert len(ps) == 20, (d, v, bb, f, len(ps))
        m = ps[0][["date", "stock_id", "y"]].copy()
        m["yhat"] = np.mean([p["yhat"].to_numpy() for p in ps], axis=0)
        m["fold"] = f
        out.append(m)
    return pd.concat(out, ignore_index=True)


def mcnemar(ha, hb):
    b, c = int((ha & ~hb).sum()), int((~ha & hb).sum())
    z = (b - c) / math.sqrt(b + c) if b + c else 0.0
    return b, c, 0.5 * math.erfc(z / math.sqrt(2))   # 1-sided p for "A better"


for bb in ["lstm", "transformer"]:
    E_ = {k: ens(d, v, bb) for k, (d, v) in SRC.items()}
    base = E_["price"]
    ok = base.y != 0
    hits = {k: (np.sign(e.yhat) == np.sign(e.y))[ok].to_numpy() for k, e in E_.items()}
    fold = base.fold[ok].to_numpy()
    print(f"== {bb}: test DA % pooled (n={ok.sum()}) and per period")
    for k, h in hits.items():
        print(f"  {k:5s} {h.mean() * 100:.2f}  " + " ".join(f"{f} {h[fold == f].mean() * 100:.1f}" for f in FOLDS))
    for a, b in [("r10", "price"), ("r21", "r10"), ("r22", "r10"), ("r25", "r10"), ("r25", "r22")]:
        x, y, p = mcnemar(hits[a], hits[b])
        per = sum(hits[a][fold == f].mean() > hits[b][fold == f].mean() for f in FOLDS)
        print(f"  {a} vs {b}: DA {(hits[a].mean() - hits[b].mean()) * 100:+.2f} pp, only-{a}-right {x}, only-{b}-right {y}, "
              f"McNemar p {p:.4f}, better in {per}/6 periods")

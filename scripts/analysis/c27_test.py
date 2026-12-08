import os
# c27: test DA (McNemar, periods won) and per-period std / corr / MSE of 20-seed ensembles: r26 vs r10, r25, price.
import glob, math
import numpy as np
import pandas as pd
E = os.environ.get("PL_EXP", "outputs")
SRC = {"price": (f"{E}/c10_seeds20/results_c10_r10/runs", "price"), "r10": (f"{E}/c10_seeds20/results_c10_r10/runs", "news"),
       "r25": (f"{E}/c25_seeds20/results_r25/runs", "news"), "r26": (f"{E}/c27_seeds20/results_r26/runs", "news")}
FOLDS = ["2024H1", "2024H2", "2025H1", "2025H2", "2026H1", "2026H2"]
def ens(d, v, bb):
    out = []
    for f in FOLDS:
        ps = [pd.read_csv(p, usecols=["date", "stock_id", "y", "yhat"]) for p in sorted(glob.glob(f"{d}/{v}_{bb}/s*/{f}/predictions.csv"))]
        assert len(ps) == 20, (d, v, bb, f, len(ps))
        m = ps[0][["date", "stock_id", "y"]].copy(); m["yhat"] = np.mean([p["yhat"].to_numpy() for p in ps], axis=0); m["fold"] = f
        out.append(m)
    return pd.concat(out, ignore_index=True)
for bb in ["lstm", "transformer"]:
    E_ = {k: ens(d, v, bb) for k, (d, v) in SRC.items()}
    ok = E_["price"].y != 0; fold = E_["price"].fold[ok].to_numpy()
    hits = {k: (np.sign(e.yhat) == np.sign(e.y))[ok].to_numpy() for k, e in E_.items()}
    print(f"== {bb} DA %")
    for k, h in hits.items():
        print(f"  {k:5s} {h.mean()*100:.2f}  " + " ".join(f"{f} {h[fold==f].mean()*100:.1f}" for f in FOLDS))
    for a, b in [("r26", "r10"), ("r26", "r25"), ("r26", "price")]:
        x = int((hits[a] & ~hits[b]).sum()); y = int((~hits[a] & hits[b]).sum()); p = 0.5 * math.erfc((x - y) / math.sqrt(x + y) / math.sqrt(2))
        per = sum(hits[a][fold == f].mean() > hits[b][fold == f].mean() for f in FOLDS)
        print(f"  {a} vs {b}: {(hits[a].mean()-hits[b].mean())*100:+.2f} pp, McNemar p {p:.4f}, better {per}/6")
    print(f"== {bb} per period: MSEx1e4 | std(yhat)x1e3 | corr")
    for k, e in E_.items():
        print(f"  {k:5s} all {((e.yhat-e.y)**2).mean()*1e4:.3f}  " + " ".join(
            f"{f} {((g.yhat-g.y)**2).mean()*1e4:.3f}|{g.yhat.std()*1e3:.2f}|{np.corrcoef(g.yhat,g.y)[0,1]:+.3f}" for f, g in e.groupby("fold")))

import os
# Test predictions (20-seed ensemble mean) of r10 (c10), r21, r22 (c22), r25 (c25): per period, std of yhat,
# corr(yhat, y), MSE x1e4, and MSE of the ensemble shrunk by its best scalar (how much error comes from scale).
import glob
import numpy as np
import pandas as pd

E = os.environ.get("PL_EXP", "outputs")
SRC = {"r10": f"{E}/c10_seeds20/results_c10_r10/runs", "r21": f"{E}/c22_seeds20/results_r21/runs",
       "r22": f"{E}/c22_seeds20/results_r22/runs", "r25": f"{E}/c25_seeds20/results_r25/runs"}
FOLDS = ["2024H1", "2024H2", "2025H1", "2025H2", "2026H1", "2026H2"]
for bb in ["lstm", "transformer"]:
    print(f"== {bb}: std(yhat)x1e3 | corr(yhat,y) | MSEx1e4 | mean news per sample")
    for k, d in SRC.items():
        out = []
        for f in FOLDS:
            ps = [pd.read_csv(p, usecols=["date", "stock_id", "y", "yhat", "n_news"]) for p in
                  sorted(glob.glob(f"{d}/news_{bb}/s*/{f}/predictions.csv"))]
            m = ps[0][["date", "stock_id", "y", "n_news"]].copy()
            m["yhat"] = np.mean([p["yhat"].to_numpy() for p in ps], axis=0)
            out.append(f"{f} {m.yhat.std() * 1e3:.2f} | {np.corrcoef(m.yhat, m.y)[0, 1]:+.3f} | "
                       f"{((m.yhat - m.y) ** 2).mean() * 1e4:.3f} | {m.n_news.mean():.0f} (n={len(ps)})")
        print(k, "\n   " + "\n   ".join(out))
    y = m.y
print("y std x1e3 by period:")
for f in FOLDS:
    p = pd.read_csv(sorted(glob.glob(f"{SRC['r10']}/news_lstm/s0/{f}/predictions.csv"))[0], usecols=["y"])
    print(f, f"{p.y.std() * 1e3:.2f}")

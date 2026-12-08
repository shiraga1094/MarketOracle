import os
# r29: test MSE per period, std(yhat), corr, DA of 5-seed ensembles (r10, r26, r29a, r29b).
import glob
import numpy as np
import pandas as pd
E = os.environ.get("PL_EXP", "outputs")
SRC = {"r10": f"{E}/r10_hl025/results_r10/runs", "r26": f"{E}/r26_peers_only/results_r26/runs",
       "r30": f"{E}/r30_peer_corr/results_r30/runs", "r31": f"{E}/r31_corr_pow4/results_r31/runs", "r32": f"{E}/r32_corr_peers/results_r32/runs"}
FOLDS = ["2024H1", "2024H2", "2025H1", "2025H2", "2026H1", "2026H2"]
for bb in ["lstm", "transformer"]:
    print(f"== {bb}: all MSE | DA ; per period MSE|std(yhat)x1e3|corr")
    for k, d in SRC.items():
        out, allm = [], []
        for f in FOLDS:
            ps = [pd.read_csv(p, usecols=["y", "yhat"]) for p in sorted(glob.glob(f"{d}/news_{bb}/s[0-4]/{f}/predictions.csv"))]
            assert len(ps) == 5, (k, f, len(ps))
            m = ps[0][["y"]].copy(); m["yhat"] = np.mean([p.yhat.to_numpy() for p in ps], 0); allm.append(m)
            out.append(f"{f} {((m.yhat-m.y)**2).mean()*1e4:.3f}|{m.yhat.std()*1e3:.2f}|{np.corrcoef(m.yhat, m.y)[0,1]:+.3f}")
        a = pd.concat(allm); ok = a.y != 0
        print(f"  {k} {((a.yhat-a.y)**2).mean()*1e4:.3f} | {(np.sign(a.yhat[ok]) == np.sign(a.y[ok])).mean()*100:.2f}\n    " + "  ".join(out))

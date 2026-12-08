import os
# r27: test MSE per period, std(yhat), corr, DA of 5-seed ensembles (r10, r25, r26, r27); learned source vector norms.
import glob
import numpy as np
import pandas as pd
import torch
E = os.environ.get("PL_EXP", "outputs")
SRC = {"r10": f"{E}/r10_hl025/results_r10/runs", "r25": f"{E}/r25_peers/results_r25/runs",
       "r26": f"{E}/r26_peers_only/results_r26/runs", "r27": f"{E}/r27_source/results_r27/runs", "r27b": f"{E}/r27b_source_init/results_r27b/runs", "r28": f"{E}/r28_source_weight/results_r28/runs"}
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
print("== learned source log-weights (own, macro, peer); exp = multiplier on the recency weight")
rows = []
for f in sorted(glob.glob(f"{E}/r28_source_weight/results_r28/runs/news_*/s*/*/model.pt")):
    w = torch.load(f, map_location="cpu", weights_only=False)["state_dict"]["src_logw"].numpy()
    bb, s_, fo = f.split("/")[-4:-1]
    rows.append(dict(bb=bb, fold=fo, own=w[0], macro=w[1], peer=w[4]))
r = pd.DataFrame(rows)
print(r.groupby(["bb", "fold"])[["own", "macro", "peer"]].mean().round(3).to_string())
r["macro_minus_own"] = r.macro - r.own; r["peer_minus_own"] = r.peer - r.own
print(r.groupby("bb")[["macro_minus_own", "peer_minus_own"]].agg(["mean", "min", "max"]).round(3).to_string())

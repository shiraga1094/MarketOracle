"""c22: paired validation comparison for any number of seeds (decide_validation.py needs exactly 60 pairs).
Pairs = news runs of the same (backbone, seed, fold) present in both dirs. Score = val_mse / val_mse_naive x 100.
Prints mean difference (ours - ref, < 0 = ours better), its standard error, wins, and the news - price gap of each
side on the same pairs (price-only runs are matched by (backbone, seed, fold) inside each dir).

    python scripts/compare_val.py <ours results dir> <ref results dir> [label]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

VAL = ["variant", "backbone", "seed", "fold", "val_mse", "val_mse_naive"]
key = ["backbone", "seed", "fold"]


def load(d):
    t = pd.read_csv(Path(d) / "metrics_all.csv", usecols=VAL)
    t["r"] = t["val_mse"] / t["val_mse_naive"] * 100
    n = t[t.variant == "news"].set_index(key)["r"]
    p = t[t.variant == "price"].set_index(key)["r"]
    return n, p


(na, pa), (nb, pb) = load(sys.argv[1]), load(sys.argv[2])
label = sys.argv[3] if len(sys.argv) > 3 else f"{sys.argv[1]} vs {sys.argv[2]}"
idx = na.index.intersection(nb.index)
d = na[idx] - nb[idx]
ga, gb = (na[idx] - pa.reindex(idx)), (nb[idx] - pb.reindex(idx))
seeds = sorted(set(idx.get_level_values("seed")))
print(f"[{label}] pairs {len(idx)} (seeds {seeds[0]}-{seeds[-1]}, n={len(seeds)}): "
      f"news ours {na[idx].mean():.3f} ref {nb[idx].mean():.3f} diff {d.mean():+.3f} "
      f"(SE {d.std(ddof=1) / np.sqrt(len(d)):.3f}), ours better {int((d < 0).sum())}/{len(d)}; "
      f"news-price gap ours {ga.mean():+.3f} ref {gb.mean():+.3f}")
for bb in ["lstm", "transformer"]:
    x = d[d.index.get_level_values("backbone") == bb]
    per = x.groupby(level="fold").agg(lambda s: f"{s.mean():+.3f} ({int((s < 0).sum())}/{len(s)})")
    print(f"  {bb}: {x.mean():+.3f}; " + ", ".join(f"{k} {v}" for k, v in per.items()))

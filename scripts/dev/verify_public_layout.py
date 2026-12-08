"""Bank / age / peer-weight caches built by this repo layout == the caches of the original per-experiment clones ($PL_HOME/exp)."""
import os, sys, numpy as np
sys.path.insert(0, ".")
from marketoracle.config import load_config, set_by_path
from marketoracle.pipeline import load_bank, news_age_days, news_peer_weight, _bank_key
E = os.path.join(os.environ.get("PL_HOME", os.path.expanduser("~/PL_Final")), "exp")  # original per-experiment clones
CASES = [("r10_hl025", "r10"), ("r22v_sector_verified", "r22v"), ("r23_related", "r23"), ("r26_peers_only", "r26"),
         ("r30_peer_corr", "r30"), ("r33_peer_price_r10", "r33"), ("r36_peer_after_close", "r36")]
def arrays(b):
    return {k: v for k, v in vars(b).items() if isinstance(v, np.ndarray)}
ok = True
for d, n in CASES:
    new = load_config(f"configs/experiments/{d}/{n}.yaml")
    old = load_config(f"{E}/{d}/configs/{n}.yaml")
    bn, bo = load_bank(new, verbose=False), load_bank(old, verbose=False)
    an, ao = arrays(bn), arrays(bo)
    extra = sorted(set(an) - set(ao))  # news_src: caches built before r27 do not store it (None)
    diff = [k for k in an if k in ao and ( an[k].shape != ao[k].shape or not np.array_equal(an[k], ao[k], equal_nan=an[k].dtype.kind == "f"))]
    same = not diff and set(ao) <= set(an)
    if diff: print("  differ:", diff, [(an[k].dtype, an[k].shape, ao[k].shape) for k in diff if k in ao])
    same &= np.array_equal(news_age_days(new, bn), news_age_days(old, bo))
    if new["model"].get("peer_corr_weight"):
        same &= np.array_equal(news_peer_weight(new, bn, verbose=False), news_peer_weight(old, bo, verbose=False))
    ok &= same
    print(f"{d}: keys {_bank_key(new)} / {_bank_key(old)}  arrays {len(an)}{"  (only in new: " + ",".join(extra) + ")" if extra else ""}  {'IDENTICAL' if same else 'DIFFERENT'}")
print("ALL IDENTICAL" if ok else "MISMATCH")

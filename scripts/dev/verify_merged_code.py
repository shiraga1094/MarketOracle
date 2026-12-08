import os
PL_HOME = os.environ.get("PL_HOME", os.path.expanduser("~/PL_Final"))  # original server layout: $PL_HOME/exp/<experiment> clones
# Rebuild banks / age_days / peer weights with the merged code (~/PL_Final/code) into a scratch processed dir and
# compare them value by value with the caches each experiment used.
import copy, pickle, shutil, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, f"{PL_HOME}/code")   # the merged code
from marketoracle.config import load_config
from marketoracle import pipeline as P

E = Path(f"{PL_HOME}/exp")
SHARED = Path(f"{PL_HOME}/data/processed")
RUNS = {"r10": "r10_hl025/configs/r10.yaml", "r21": "r21_macro/configs/r21.yaml", "r22": "r22_sector/configs/r22.yaml",
        "r23": "r23_related/configs/r23.yaml", "r25": "r25_peers/configs/r25.yaml", "r26": "r26_peers_only/configs/r26.yaml",
        "r27": "r27_source/configs/r27.yaml", "r30": "r30_peer_corr/configs/r30.yaml", "r31": "r31_corr_pow4/configs/r31.yaml",
        "r32": "r32_corr_peers/configs/r32.yaml", "r33": "r33_peer_price_r10/configs/r33.yaml",
        "r35": "r35_peer_close/configs/r35.yaml", "r36": "r36_peer_after_close/configs/r36.yaml",
        "r05": "r05_no_forum/configs/r05.yaml", "r12": "r12_no_forum/configs/r12.yaml",
        "r22v": "r22v_sector_verified/configs/r22v.yaml", "r22s": "c22_seeds20/configs/c22_r22s.yaml",
        "r25s": "c25_seeds20/configs/c25_r25s.yaml", "k10": "k_close/configs/k_k10.yaml"}
FIELDS = ["x", "y", "y_ohlc", "t_idx", "s_idx", "news_ids", "news_age", "news_pos", "close_t", "close_t1", "news_src"]
only = sys.argv[1:] or list(RUNS)
bad = 0
for name in only:
    cfg = load_config(str(E / RUNS[name]))
    orig_proc = Path(cfg["paths"]["processed"])
    key = P._bank_key(cfg)
    ob = orig_proc / f"bank_{key}.pkl"
    with open(ob, "rb") as fh:
        old = pickle.load(fh)
    tmp = Path(tempfile.mkdtemp(prefix=f"verify_{name}_", dir=f"{PL_HOME}"))
    for f in SHARED.iterdir():
        if f.suffix in (".pkl", ".csv", ".npy") and not f.name.startswith(("bank_", "age_days_", "peer_w_")):
            (tmp / f.name).symlink_to(f.resolve())
    c = copy.deepcopy(cfg)
    c["paths"]["processed"] = str(tmp)
    new = P.load_bank(c, verbose=False)
    msg = []
    for fl in FIELDS:
        a, b = getattr(old, fl, None), getattr(new, fl, None)
        if a is None:
            continue   # old bank format without this field (news_src only from r27 on)
        same = np.array_equal(a, b, equal_nan=True) if a.dtype.kind == "f" else np.array_equal(a, b)
        if not same:
            msg.append(fl)
    if cfg["model"].get("news_halflife"):
        oa = np.load(orig_proc / f"age_days_{key}.npy")
        if not np.array_equal(oa, P.news_age_days(c, new)):
            msg.append("age_days")
    if cfg["model"].get("peer_corr_weight"):
        pw = float(cfg["model"].get("peer_corr_power", 1.0))
        on = orig_proc / (f"peer_w_{key}.npy" if pw == 1.0 else f"peer_w_{key}_p{pw:g}.npy")
        if not np.array_equal(np.load(on), P.news_peer_weight(c, new, verbose=False)):
            msg.append("peer_w")
    shutil.rmtree(tmp)
    print(f"{name}: bank {key} {'IDENTICAL' if not msg else 'DIFFERS in ' + ', '.join(msg)} (rows {len(new)}, K {new.news_ids.shape[1]})", flush=True)
    bad += bool(msg)
print("ALL IDENTICAL" if not bad else f"{bad} differ")

import os
PL_HOME = os.environ.get("PL_HOME", os.path.expanduser("~/PL_Final"))  # original server layout: $PL_HOME/exp/<experiment> clones
# Same seed -> same initial weights and same forward output, experiment code vs merged code (one config each).
import importlib, sys, torch, yaml
E = f"{PL_HOME}/exp"
RUNS = {"r10": "r10_hl025/configs/r10.yaml", "r26": "r26_peers_only/configs/r26.yaml", "r27": "r27_source/configs/r27.yaml",
        "r27b": "r27b_source_init/configs/r27b.yaml", "r28": "r28_source_weight/configs/r28.yaml",
        "r30": "r30_peer_corr/configs/r30.yaml", "r36": "r36_peer_after_close/configs/r36.yaml"}


def build(code_dir, cfg_path, seed=3):
    for m in [k for k in sys.modules if k.startswith("marketoracle")]:
        del sys.modules[m]
    sys.path.insert(0, code_dir)
    T = importlib.import_module("marketoracle.train")
    cfg = yaml.safe_load(open(cfg_path))
    torch.manual_seed(seed)
    m = T.build_model(cfg, n_features=14, news_dim=768).eval()
    sys.path.pop(0)
    torch.manual_seed(11)
    B, K, W = 4, 9, cfg["data"]["window"]
    inp = dict(x=torch.randn(B, W, 14), news_emb=torch.randn(B, K, 768), news_mask=torch.rand(B, K) > 0.2,
               news_age=torch.randint(0, 7, (B, K)), news_pos=torch.zeros(B, K, dtype=torch.long),
               news_age_days=torch.rand(B, K) * 5)
    if cfg["model"].get("news_source") or cfg["model"].get("news_source_weight"):
        inp["news_src"] = torch.randint(0, 5, (B, K))
    if cfg["model"].get("peer_corr_weight"):
        inp["news_logw_extra"] = torch.randn(B, K) * 0.2
    with torch.no_grad():
        return m.state_dict(), m(**inp)


bad = 0
for n, c in RUNS.items():
    sa, ya = build(f"{E}/{c.split('/')[0]}", f"{E}/{c}")
    sb, yb = build(f"{PL_HOME}/code", f"{E}/{c}")
    same = sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa) and torch.equal(ya, yb)
    bad += not same
    print(f"{n}: {'IDENTICAL' if same else 'DIFFERS'} ({len(sa)} tensors)")
print("ALL IDENTICAL" if not bad else f"{bad} differ")

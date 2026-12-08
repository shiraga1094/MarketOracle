import os
PL_HOME = os.environ.get("PL_HOME", os.path.expanduser("~/PL_Final"))  # original server layout: $PL_HOME/exp/<experiment> clones
"""r09 pre-run check (CPU). Writes only the age_days cache into r09's own processed dir (and temp files).
1. configs: r09 = r07 + news_days 7 + model.news_halflife (+ paths); r09 data == r06 data -> same bank key.
2. exact age: age_days = (cutoff - ts) / 86400 per headline; floor(age_days) == bank integer age (asserted in
   pipeline.news_age_days); zero-news share and where the recency weight puts its mass.
3. identity: with news_halflife unset, the r09 code gives bit-identical outputs to the r07 code
   (same seed, same 64 real samples, lstm + transformer, eval and train mode).
   Extra: H = 1e9 (all weights ~1) through the new float-mask path ~= the unweighted output."""
import copy
import io
import subprocess
import sys
import tempfile

import numpy as np
import yaml

R06 = f"{PL_HOME}/exp/r06_next_open"
R07 = f"{PL_HOME}/exp/r07_news_1d"
R09 = f"{PL_HOME}/exp/r09_halflife"
sys.path.insert(0, R09)
from marketoracle.config import load_config  # noqa: E402
from marketoracle.pipeline import _bank_key, load_bank, load_news_features, news_age_days  # noqa: E402

# 1. configs
c6, c7, c9 = (load_config(p) for p in (f"{R06}/configs/r06.yaml", f"{R07}/configs/r07.yaml", f"{R09}/configs/r09.yaml"))
a, b = copy.deepcopy(c7), copy.deepcopy(c9)
assert a["data"].pop("news_days") == 1 and b["data"].pop("news_days") == 7
assert "news_halflife" not in a["model"] and b["model"].pop("news_halflife") == 0.5
for k in ("processed", "runs", "results"):
    a["paths"].pop(k); b["paths"].pop(k)
assert a == b, "r09.yaml differs from r07.yaml beyond news_days / news_halflife / paths"
assert c9["data"] == c6["data"] and _bank_key(c9) == _bank_key(c6)
print(f"config check OK: r09 = r07 + news_days 7 + model.news_halflife 0.5; bank key {_bank_key(c9)} == r06")

# 2. exact age
bank = load_bank(c9, verbose=False)
age = news_age_days(c9, bank)
valid = bank.news_ids >= 0
cnt = valid.sum(1)
print(f"samples {len(bank)}; zero-news {np.mean(cnt == 0) * 100:.1f} % ({np.sum(cnt == 0)}); headlines/sample {cnt.mean():.2f}")
av = age[valid]
print(f"age_days of headlines: min {av.min():.4f} median {np.median(av):.3f} max {av.max():.4f}; "
      f"share < 1 day {np.mean(av < 1) * 100:.1f} %")
H = c9["model"]["news_halflife"]
w = np.where(valid, 0.5 ** (age / H), 0.0)
has = cnt > 0
young = (w * (age < 1)).sum(1)[has] / w.sum(1)[has]
print(f"H={H}: per-sample share of total weight on headlines < 1 day old: mean {young.mean() * 100:.1f} %; "
      f"samples whose newest headline is >= 1 day old: {np.mean(has & ~((age < 1) & valid).any(1)) * 100:.1f} %")

# 3. identity of a tiny forward pass
emb, _ = load_news_features(c9)
rows = np.flatnonzero(cnt > 0)[::700][:64]
ids = bank.news_ids[rows]
tmp = tempfile.mkdtemp(prefix="r09chk_")
np.savez(f"{tmp}/inp.npz", x=bank.x[rows], ids=ids, emb=np.asarray(emb)[np.clip(ids, 0, None)].astype(np.float32),
         age=bank.news_age[rows], pos=bank.news_pos[rows], age_days=age[rows])
cfg_unset = copy.deepcopy(c9); cfg_unset["model"].pop("news_halflife")
yaml.safe_dump(cfg_unset, open(f"{tmp}/unset.yaml", "w"))
for hl, name in ((1e9, "flat"), (0.5, "h05")):
    c = copy.deepcopy(c9); c["model"]["news_halflife"] = hl
    yaml.safe_dump(c, open(f"{tmp}/{name}.yaml", "w"))

CHILD = r'''
import sys, io, numpy as np, torch
root, cfgp, tmp = sys.argv[1:4]
sys.path.insert(0, root)
from marketoracle.config import load_config
from marketoracle.train import build_model
torch.use_deterministic_algorithms(True)
cfg = load_config(cfgp); d = np.load(tmp + "/inp.npz")
out = []
for bb in ("lstm", "transformer"):
    cfg["model"]["backbone"] = bb
    torch.manual_seed(0)
    m = build_model(cfg, d["x"].shape[-1], d["emb"].shape[-1])
    inp = dict(x=torch.as_tensor(d["x"]), news_emb=torch.as_tensor(d["emb"]), news_mask=torch.as_tensor(d["ids"] >= 0),
               news_age=torch.as_tensor(d["age"]), news_pos=torch.as_tensor(d["pos"]))
    if cfg["model"].get("news_halflife") is not None:
        inp["news_age_days"] = torch.as_tensor(d["age_days"])
    for train in (False, True):
        m.train(train); torch.manual_seed(1)
        with torch.no_grad():
            out.append(m(**inp).numpy())
buf = io.BytesIO(); np.save(buf, np.stack(out)); sys.stdout.buffer.write(buf.getvalue())
'''


def run(root, cfg):
    r = subprocess.run([sys.executable, "-c", CHILD, root, f"{tmp}/{cfg}.yaml", tmp], capture_output=True,
                       env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, r.stderr.decode()[-2000:]
    return np.load(io.BytesIO(r.stdout))


o7, o9 = run(R07, "unset"), run(R09, "unset")
ident = np.array_equal(o7, o9)
print(f"TEST identity (news_halflife unset, r07 code vs r09 code, 64 samples x lstm/transformer x eval/train): "
      f"bit-identical {ident}, max |diff| {np.abs(o7 - o9).max():.3e}")
of, oh = run(R09, "flat"), run(R09, "h05")
print(f"H=1e9 (flat weights, float-mask path) vs unset: max |diff| {np.abs(of - o9).max():.3e}; "
      f"H=0.5 vs unset: max |diff| {np.abs(oh - o9).max():.3e} (must be > 0)")
assert ident and np.allclose(of, o9, atol=1e-5) and np.abs(oh - o9).max() > 1e-4
print("ALL OK")

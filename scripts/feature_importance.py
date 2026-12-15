"""Permutation feature importance of the trained models, measured on the VALIDATION periods.

For every saved run (fold x seed) one input feature is shuffled across the validation samples
(its whole 20-day column moves together, so the time pattern inside a sample is kept) and the
increase of the validation MSE and the drop of the validation rank IC are recorded. News inputs
are kept unchanged; "news (all headlines)" removes all headlines.

    python scripts/feature_importance.py --config configs/tuned.yaml --model news_transformer
"""
import argparse

import _common  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from marketoracle.config import load_config, resolve
from marketoracle.pipeline import load_bank, news_features_for
from marketoracle.train import build_model, daily_ic, fold_split, news_extra_x

ap = argparse.ArgumentParser()
ap.add_argument("--config")
ap.add_argument("--model", default="news_transformer")
ap.add_argument("--repeats", type=int, default=3)
args = ap.parse_args()

cfg = load_config(args.config)
results = resolve(cfg, "results")
runs = sorted((results / "runs" / args.model).glob("s*/*/model.pt"))
if not runs:
    raise SystemExit(f"no saved models under {results}/runs/{args.model}")
dev = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(0)
bank, feats, rows = None, None, []

for path in runs:
    ck = torch.load(path, map_location=dev, weights_only=False)
    rc = ck["config"]
    if bank is None:
        bank = load_bank(rc, verbose=False)
        feats = news_features_for(rc)
        feats_t = None if feats is None else torch.as_tensor(np.asarray(feats), device=dev, dtype=torch.float16)
        ex = news_extra_x(rc, bank)
        X = bank.x if ex is None else np.concatenate([bank.x, ex], -1)
        names = bank.panel.feat_names + (["news_tone", "news_count"] if ex is not None else [])
    model = build_model(rc, X.shape[-1], feats.shape[1] if feats is not None else 768,
                        len(bank.panel.stock_ids)).to(dev)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    va = fold_split(bank, ck["fold"], rc["evaluation"]["val_months"])["val"]
    sc = ck["scaler"]
    mu, sd = sc["mu"].to(dev), sc["sd"].to(dev)
    x0 = torch.as_tensor(X[va], device=dev)
    y, dates = bank.y[va], bank.dates[va]
    ids = torch.as_tensor(bank.news_ids[va], device=dev)

    @torch.no_grad()
    def run(x, drop_news=False):
        inp = {"x": ((x - mu) / sd).clamp(-5, 5)}
        if rc["model"].get("stock_embedding"):
            inp["stock"] = torch.as_tensor(bank.s_idx[va], device=dev)
        if rc["model"]["use_news"]:
            mask = ids >= 0
            if drop_news:
                mask = torch.zeros_like(mask)
            inp.update(news_emb=feats_t[ids.clamp(min=0)].float(), news_mask=mask,
                       news_age=torch.as_tensor(bank.news_age[va], device=dev),
                       news_pos=torch.as_tensor(bank.news_pos[va], device=dev))
        p = model(**inp).float()
        p = (p if p.ndim == 1 else p[:, 3]).cpu().numpy() * sc["y_sd"]
        return float(np.mean((p - y) ** 2)), daily_ic(p, y, dates)

    base_mse, base_ic = run(x0)
    tests = [(n, j) for j, n in enumerate(names)]
    for name, j in tests:
        for _ in range(args.repeats):
            x = x0.clone()
            x[:, :, j] = x0[torch.as_tensor(rng.permutation(len(va)), device=dev), :, j]
            mse, ic = run(x)
            rows.append({"run": str(path.parent), "feature": name, "d_mse_pct": 100 * (mse / base_mse - 1),
                         "d_ic": base_ic - ic})
    if rc["model"]["use_news"]:
        mse, ic = run(x0, drop_news=True)
        rows.append({"run": str(path.parent), "feature": "news (all headlines)",
                     "d_mse_pct": 100 * (mse / base_mse - 1), "d_ic": base_ic - ic})

d = pd.DataFrame(rows).groupby(["run", "feature"]).mean().reset_index()
g = d.groupby("feature").agg(d_mse_pct=("d_mse_pct", "mean"), d_mse_se=("d_mse_pct", "sem"),
                             d_ic=("d_ic", "mean"), d_ic_se=("d_ic", "sem"))
g["t_ic"] = g.d_ic / g.d_ic_se
g = g.sort_values("d_ic", ascending=False)
out = results / f"feature_importance_{args.model}.csv"
g.to_csv(out)
with pd.option_context("display.width", 160):
    print(f"{len(runs)} runs; positive = shuffling the feature hurts (feature is useful)\n")
    print(g.round(4).to_string())

fig, axes = plt.subplots(1, 2, figsize=(11, 0.32 * len(g) + 1.5), sharey=True)
ypos = np.arange(len(g))[::-1]
for ax, col, se, label in [(axes[0], "d_ic", "d_ic_se", "drop of validation IC"),
                           (axes[1], "d_mse_pct", "d_mse_se", "increase of validation MSE (%)")]:
    v = g[col].to_numpy()
    ax.barh(ypos, v, xerr=g[se].to_numpy(), color=np.where(v > 0, "#2a6fdb", "#c9c9c9"), height=0.65)
    ax.axvline(0, color="#666666", lw=0.8)
    ax.set_xlabel(label)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_yticks(ypos, g.index)
fig.suptitle(f"Permutation importance — {args.model} ({len(runs)} runs, validation periods)", x=0.01, ha="left")
fig.tight_layout()
fp = results / "figures" / f"feature_importance_{args.model}.png"
fp.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(fp, dpi=130)
print(f"\nsaved {out} and {fp}")

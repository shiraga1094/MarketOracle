"""Next-day price forecast for one trading day with a trained model, plus the headlines it attended to.

    python scripts/predict.py --run results/runs/news_lstm/s0/2026H2 --date 2026-11-04
    python scripts/predict.py --run results/runs/news_lstm/s0/2026H2 --date 2026-11-04 --stock 2330 --top 5
"""
import argparse
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import pandas as pd
import torch

from marketoracle.config import resolve
from marketoracle.pipeline import load_bank, news_features_for
from marketoracle.train import apply_calibration, build_model, news_extra_x

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="run directory containing model.pt")
ap.add_argument("--date", help="decision day t (default: last day in the data)")
ap.add_argument("--stock", help="only this stock id")
ap.add_argument("--top", type=int, default=3, help="headlines to show per stock (news models)")
args = ap.parse_args()

ckpt = torch.load(Path(args.run) / "model.pt", map_location="cpu", weights_only=False)
cfg = ckpt["config"]
bank = load_bank(cfg, verbose=False)
day = pd.Timestamp(args.date) if args.date else bank.dates.max()
idx = np.flatnonzero(bank.dates == day)
if args.stock:
    idx = idx[bank.stocks[idx] == args.stock]
if len(idx) == 0:
    raise SystemExit(f"no samples for {day.date()} {args.stock or ''}")

feats = news_features_for(cfg)
X = bank.x if (ex := news_extra_x(cfg, bank)) is None else np.concatenate([bank.x, ex], -1)
model = build_model(cfg, X.shape[-1], feats.shape[1] if feats is not None else 768, len(bank.panel.stock_ids))
model.load_state_dict(ckpt["state_dict"])
model.eval()
sc = ckpt["scaler"]
x = ((torch.as_tensor(X[idx]) - sc["mu"]) / sc["sd"]).clamp(-5, 5)
inp = {"x": x}
if cfg["model"].get("stock_embedding"):
    inp["stock"] = torch.as_tensor(bank.s_idx[idx])
if cfg["model"]["use_news"]:
    ids = torch.as_tensor(bank.news_ids[idx])
    inp.update(news_emb=torch.as_tensor(np.asarray(feats)[ids.clamp(min=0).numpy()]).float(), news_mask=ids >= 0,
               news_age=torch.as_tensor(bank.news_age[idx]), news_pos=torch.as_tensor(bank.news_pos[idx]))
with torch.no_grad():
    yhat, attn = model(**inp, return_attn=cfg["model"]["use_news"]) if cfg["model"]["use_news"] else (model(**inp), None)
yhat = yhat.numpy() * sc["y_sd"]
if ckpt.get("calibration"):
    yhat = apply_calibration(yhat, ckpt["calibration"])
ohlc_hat = None
if yhat.ndim == 2:  # OHLC head: (open, high, low, close)
    ohlc_hat, yhat = yhat, yhat[:, 3]

names = pd.read_csv(resolve(cfg, "raw") / "top50_info.csv", dtype={"stock_id": str}).set_index("stock_id")["stock_name"]
texts = pd.Index(pd.read_pickle(resolve(cfg, "processed") / "news.pkl")["title"].unique()) if attn is not None else None
next_day = bank.panel.dates[bank.t_idx[idx[0]] + 1].date()
print(f"decision day {day.date()} (close) -> forecast for {next_day}\n")
out = pd.DataFrame({"stock": bank.stocks[idx], "name": [names.get(s, "") for s in bank.stocks[idx]],
                    "close": bank.close_t[idx], "pred_close": bank.close_t[idx] * np.exp(yhat),
                    "pred_ret_%": np.expm1(yhat) * 100,
                    "actual_close": bank.close_t1[idx],
                    "actual_ret_%": np.expm1(bank.y[idx]) * 100, "headlines": bank.news_count()[idx]})
if ohlc_hat is not None:
    for j, k in enumerate(["open", "high", "low"]):
        out.insert(4 + j, f"pred_{k}", bank.base_t1[idx] * np.exp(ohlc_hat[:, j]))
print(out.sort_values("pred_ret_%", ascending=False).to_string(index=False, float_format=lambda v: f"{v:.2f}"))

if attn is not None and args.top > 0:
    print("\nMost attended headlines (attention of the last window day, null key excluded):")
    w = attn[:, -1, 1:].numpy()                       # [B, K]
    for row, i in enumerate(idx):
        valid = bank.news_ids[i] >= 0
        if not valid.any():
            continue
        order = np.argsort(-np.where(valid, w[row], -1))[:args.top]
        print(f"\n{bank.stocks[i]} {names.get(bank.stocks[i], '')}  (null-key weight {attn[row, -1, 0]:.2f})")
        for k in order:
            if valid[k]:
                print(f"  {w[row, k]:.3f}  [{bank.news_age[i, k]}d] {texts[bank.news_ids[i, k]]}")

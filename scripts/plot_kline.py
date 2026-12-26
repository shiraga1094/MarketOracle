"""Predicted vs actual K-line (candlestick) chart for one stock.

Default layout "overlay": one chart, each day shows the actual candle (filled, left) next to the
predicted candle (hollow, right) on the same price axis. "--layout split" draws two panels.
Each predicted candle is a one-day-ahead forecast: the candle of day d+1 is predicted at the
close of day d from information up to d (it is not a recursive multi-day simulation).
Seeds are averaged. Taiwan colour convention: red = close >= open, green = close < open.

    python scripts/plot_kline.py --stock 2330                       # last 60 test days, news LSTM
    python scripts/plot_kline.py --stock 2317 --model price_transformer --start 2025-03-01 --end 2025-05-31
    python scripts/plot_kline.py --stock 2330 --model ridge_baseline
    python scripts/plot_kline.py --stock 2330 --layout split
    python scripts/plot_kline.py --config configs/tuned_open_tone.yaml --stock 2330   # open decision

Open-decision runs (data.decision=open) forecast only open -> close of day d+1, made at its 09:00 open:
the predicted candle is the actual open to the predicted close (body only, no high/low forecast), and
the actual candles are read from the processed price file.
"""
import argparse
from pathlib import Path

import _common  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle

from marketoracle.config import load_config, resolve

UP, DOWN, TEXT, TEXT2, GRID = "#ec4647", "#008a17", "#191919", "#666666", "#e5e5e5"

ap = argparse.ArgumentParser()
ap.add_argument("--config")
ap.add_argument("--stock", default="2330")
ap.add_argument("--model", default="news_lstm", help="run family under results/runs, e.g. news_lstm, ridge_baseline")
ap.add_argument("--start", help="first target date (default: last --days test days)")
ap.add_argument("--end")
ap.add_argument("--days", type=int, default=60)
ap.add_argument("--layout", choices=["overlay", "split"], default="overlay",
                help="overlay: actual and predicted candles side by side in one chart; split: two panels")
ap.add_argument("--out")
args = ap.parse_args()

cfg = load_config(args.config)
results = resolve(cfg, "results")
files = sorted((results / "runs" / args.model).glob("s*/*/predictions.csv"))
if not files:
    raise SystemExit(f"no predictions under results/runs/{args.model}")
p = pd.concat([pd.read_csv(f, dtype={"stock_id": str}, parse_dates=["date", "target_date"]) for f in files])
p = p[p.stock_id == args.stock]
cols = ["pred_open", "pred_high", "pred_low", "pred_close"]
open_mode = cfg["data"].get("decision", "close") == "open"
if open_mode:  # forecast made at the open: predicted candle = actual open -> predicted close
    px = pd.read_csv(resolve(cfg, "processed") / f"prices_{cfg['data']['price_source']}.csv",
                     dtype={"stock_id": str}, parse_dates=["date"])
    px = px[px.stock_id == args.stock].set_index("date")[["open", "high", "low", "close"]]
    d = (p.groupby("target_date").agg(pred_close=("pred_close", "mean"), seeds=("pred_close", "size"))
         .join(px, how="inner").sort_index())
    d["pred_open"] = d["open"]
    d["pred_high"] = d[["pred_open", "pred_close"]].max(axis=1)
    d["pred_low"] = d[["pred_open", "pred_close"]].min(axis=1)
else:
    if not set(cols) <= set(p.columns):
        raise SystemExit(f"{args.model} predicts only the close (train with model.target=ohlc)")
    d = (p.groupby("target_date")
         .agg(**{c: (c, "mean") for c in cols}, open=("open_t1", "first"), high=("high_t1", "first"),
              low=("low_t1", "first"), close=("close_t1", "first"), seeds=("pred_close", "size"))
         .sort_index())
if args.start:
    d = d[d.index >= pd.Timestamp(args.start)]
if args.end:
    d = d[d.index <= pd.Timestamp(args.end)]
if not args.start:
    d = d.tail(args.days)
d = d.dropna(subset=["open", "high", "low", "close"])
if d.empty:
    raise SystemExit("no candles in the selected range")

names = pd.read_csv(resolve(cfg, "raw") / "top50_info.csv", dtype={"stock_id": str}).set_index("stock_id")["stock_name"]
name = names.get(args.stock, "")



def candles(ax, o, h, l, c, offset=0.0, width=0.64, hollow=False):
    """Filled candles (actual) or hollow candles (predicted), shifted by `offset` within each day."""
    for i in range(len(o)):
        col = UP if c[i] >= o[i] else DOWN
        x = i + offset
        lo, hi = min(o[i], c[i]), max(o[i], c[i])
        ax.vlines(x, l[i], lo, color=col, lw=1)
        ax.vlines(x, hi, h[i], color=col, lw=1)
        ax.add_patch(Rectangle((x - width / 2, lo), width, max(hi - lo, 1e-4 * hi),
                               facecolor="white" if hollow else col, edgecolor=col, lw=1.2 if hollow else 0.8,
                               zorder=3))


plt.rcParams.update({"font.family": ["Noto Sans CJK TC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"],
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID,
                     "axes.axisbelow": True, "figure.dpi": 130})
A = [d[c].to_numpy() for c in ["open", "high", "low", "close"]]
P = [d[c].to_numpy() for c in cols]
mape = np.mean(np.abs(d.pred_close / d.close - 1)) * 100
if open_mode:  # direction of the day: close vs open
    hit = np.mean(np.sign(d.pred_close - d.open) == np.sign(d.close - d.open)) * 100
    desc = (f"{args.model}, open decision (forecast at 09:00 open → close), {int(d.seeds.max())} seeds avg — "
            f"close MAPE {mape:.2f}%, direction hit {hit:.0f}%")
else:
    hit = np.mean((np.sign(d.pred_close - d.close.shift(1)) == np.sign(d.close.diff())).iloc[1:]) * 100
    desc = f"{args.model}, one-day-ahead, {int(d.seeds.max())} seeds avg — close MAPE {mape:.2f}%, direction hit {hit:.0f}%"

if args.layout == "overlay":
    fig, ax = plt.subplots(figsize=(13, 5.5))
    candles(ax, *A, offset=-0.2, width=0.36)
    candles(ax, *P, offset=+0.2, width=0.36, hollow=True)
    ax.legend(handles=[Patch(facecolor=TEXT2, edgecolor=TEXT2, label="actual (filled)"),
                       Patch(facecolor="white", edgecolor=TEXT2, label="predicted (hollow)"),
                       Patch(facecolor=UP, label="up (close ≥ open)"), Patch(facecolor=DOWN, label="down")],
              loc="best", frameon=False, ncol=2)
    ax.set_title(f"{args.stock} {name} — actual vs predicted K-line\n{desc}", loc="left", color=TEXT, fontsize=10)
    ax.set_ylabel("price (TWD)")
    xa = ax
else:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, sharey=True)
    candles(a1, *A)
    candles(a2, *P, hollow=True)
    a2.plot(np.arange(len(d)), A[3], color=TEXT2, lw=1, alpha=0.7, label="actual close")
    a2.legend(loc="best", frameon=False)
    a1.set_title(f"{args.stock} {name} — actual K-line", loc="left", color=TEXT)
    a2.set_title(f"predicted K-line ({desc})", loc="left", color=TEXT, fontsize=10)
    for a in (a1, a2):
        a.set_ylabel("price (TWD)")
    xa = a2
step = max(1, len(d) // 12)
xa.set_xticks(np.arange(len(d))[::step], [t.strftime("%Y-%m-%d") for t in d.index[::step]], rotation=30, ha="right")
xa.set_xlim(-1, len(d))
fig.tight_layout()
suffix = "" if args.layout == "overlay" else "_split"
out = Path(args.out) if args.out else results / "figures" / f"kline_{args.stock}_{args.model}{suffix}.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out)
print(f"saved {out}  ({len(d)} days {d.index.min().date()} .. {d.index.max().date()}, "
      f"close MAPE {mape:.2f}%, direction hit {hit:.0f}%)")

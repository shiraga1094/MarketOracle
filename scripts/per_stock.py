"""Test-period performance per industry and per stock (the pooled DA can hide differences).

For each group: samples, mean headlines per sample, DA, R²oos vs the naive forecast for the
price-only and the news model, and the news gain (MSE reduction, with a t-statistic over days).

    python scripts/per_stock.py --config configs/tuned.yaml --backbone transformer
"""
import argparse

import _common  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from marketoracle.config import load_config, resolve

ap = argparse.ArgumentParser()
ap.add_argument("--config")
ap.add_argument("--backbone", default="transformer")
ap.add_argument("--min-stocks", type=int, default=2, help="industries with fewer stocks are pooled as 'other'")
args = ap.parse_args()

cfg = load_config(args.config)
res = resolve(cfg, "results")


def load(model):
    files = sorted((res / "runs" / model).glob("s*/*/predictions.csv"))
    p = pd.concat(pd.read_csv(f, dtype={"stock_id": str}) for f in files)
    return p.groupby(["date", "stock_id"]).agg(y=("y", "first"), yhat=("yhat", "mean"), n_news=("n_news", "first"))


price, news = load(f"price_{args.backbone}"), load(f"news_{args.backbone}")
d = news.rename(columns={"yhat": "news"}).join(price["yhat"].rename("price")).reset_index()
info = pd.read_csv(resolve(cfg, "raw") / "top50_info.csv", dtype={"stock_id": str}).set_index("stock_id")
d["name"] = d.stock_id.map(info.stock_name)
ind = d.stock_id.map(info.industry_category)
size = info.groupby("industry_category").size()
d["industry"] = ind.where(ind.map(size) >= args.min_stocks, "其他 / other")
d["e_news"], d["e_price"], d["e_zero"] = (d.y - d.news) ** 2, (d.y - d.price) ** 2, d.y ** 2


def summarise(g):
    nz = g.y != 0
    daily = g.groupby("date")[["e_price", "e_news"]].mean()
    diff = daily.e_price - daily.e_news
    return pd.Series({
        "stocks": g.stock_id.nunique(), "samples": len(g), "news/sample": g.n_news.mean(),
        "DA price %": 100 * np.mean(np.sign(g.price[nz]) == np.sign(g.y[nz])),
        "DA news %": 100 * np.mean(np.sign(g.news[nz]) == np.sign(g.y[nz])),
        "R2oos price %": 100 * (1 - g.e_price.mean() / g.e_zero.mean()),
        "R2oos news %": 100 * (1 - g.e_news.mean() / g.e_zero.mean()),
        "news gain %": 100 * (g.e_price.mean() - g.e_news.mean()) / g.e_price.mean(),
        "t gain": diff.mean() / diff.std() * np.sqrt(len(diff)),
    })


by_ind = d.groupby("industry").apply(summarise, include_groups=False).sort_values("samples", ascending=False)
by_stock = d.assign(sid=d.stock_id).groupby(["sid", "name", "industry"]).apply(summarise, include_groups=False)
by_stock.index.names = ["stock_id", "name", "industry"]
by_stock = by_stock.sort_values("news gain %", ascending=False)
by_ind.to_csv(res / f"per_industry_{args.backbone}.csv")
by_stock.to_csv(res / f"per_stock_{args.backbone}.csv")
fmt = lambda v: f"{v:.2f}"
with pd.option_context("display.width", 220, "display.max_rows", 100):
    print("== per industry ==")
    print(by_ind.to_string(float_format=fmt))
    print("\n== per stock (sorted by news gain) ==")
    print(by_stock.to_string(float_format=fmt))

plt.rcParams["font.family"] = ["Noto Sans CJK TC", "Noto Sans CJK JP", "DejaVu Sans"]
fig, ax = plt.subplots(figsize=(8, 0.4 * len(by_ind) + 1.5))
yp = np.arange(len(by_ind))[::-1]
v = by_ind["news gain %"].to_numpy()
ax.barh(yp, v, color=np.where(v > 0, "#2a6fdb", "#e07b39"), height=0.65)
for y_, val, t, n in zip(yp, v, by_ind["t gain"], by_ind["stocks"]):
    ax.text(val + (0.05 if val >= 0 else -0.05), y_, f"t={t:.1f}, {int(n)} stocks", va="center",
            ha="left" if val >= 0 else "right", fontsize=8, color="#444444")
ax.axvline(0, color="#666666", lw=0.8)
ax.set_yticks(yp, by_ind.index)
ax.set_xlabel("MSE reduction from adding news (%)  — positive = news helps")
ax.set_title(f"News gain per industry ({args.backbone}, test 2024-01 … 2026-11)", loc="left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fp = res / "figures" / f"per_industry_{args.backbone}.png"
fp.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(fp, dpi=130)
print(f"\nsaved {fp}")

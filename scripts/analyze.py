"""Aggregate walk-forward results and test the two proposed outcomes.

Outcome 1 - news carries information not in prices: compare the news model with the price-only
            model on the pooled 2024-2026 test predictions (MSE, DA, Sharpe) + Diebold-Mariano.
Outcome 2 - the gain is not a coincidence: does news win in *every* test period? (per-fold table,
            sign test across folds).

Predictions of the seeds are averaged (seed ensemble) before computing pooled metrics.

    python scripts/analyze.py            # writes results/report.md and results/figures/*.png
"""
import argparse

import _common  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from marketoracle.config import load_config, resolve
from marketoracle.metrics import daily_portfolio, diebold_mariano, evaluate

# Reference categorical palette (dataviz skill), fixed order; first three validate all-pairs.
C_NEWS, C_PRICE, C_BH = "#257de0", "#f47230", "#00b894"
C_EXTRA = ["#f2a600", "#ee7fac"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "lines.linewidth": 2, "figure.dpi": 130,
})
COLORS = {"news": C_NEWS, "price": C_PRICE, "sentiment": C_EXTRA[0], "news_untimed": C_EXTRA[1],
          "price_tone": C_PRICE}
LABELS = {"news": "News + price (MarketOracle)", "price": "Price only", "sentiment": "Sentiment score + price",
          "news_untimed": "News, not time-organised", "price_tone": "Price + tone (no news branch)", "naive": "Naive random walk (r̂=0)",
          "mean": "Historical mean return", "ridge": "Ridge regression (linear AR)",
          "ridge_news": "Ridge + FinBERT tone (linear price+news)"}

ap = argparse.ArgumentParser()
ap.add_argument("--config")
ap.add_argument("--cost-bps", type=float, default=0.0)
args = ap.parse_args()
cfg = load_config(args.config)
results = resolve(cfg, "results")
figdir = results / "figures"
figdir.mkdir(parents=True, exist_ok=True)
fold_order = [f["name"] for f in cfg["evaluation"]["folds"]]

# ---- load predictions, build seed ensembles --------------------------------------------------
preds = []
for f in sorted((results / "runs").glob("*/s*/*/predictions.csv")):
    vb, seed, fold = f.parts[-4], int(f.parts[-3][1:]), f.parts[-2]
    variant, backbone = vb.rsplit("_", 1)
    p = pd.read_csv(f, dtype={"stock_id": str}, parse_dates=["date"])
    preds.append(p.assign(variant=variant, backbone=backbone, seed=seed, fold=fold))
if not preds:
    raise SystemExit("no runs found - run scripts/run_experiments.py first")
allp = pd.concat(preds, ignore_index=True)
keys = ["variant", "backbone", "fold", "date", "stock_id"]
ens = (allp.groupby(keys, as_index=False)
       .agg(y=("y", "first"), yhat=("yhat", "mean"), close_t=("close_t", "first"),
            close_t1=("close_t1", "first"), n_news=("n_news", "first"), n_seeds=("seed", "nunique")))
variants = [v for v in ["price", "news", "sentiment", "news_untimed", "price_tone"] if v in ens["variant"].unique()]
backbones = [b for b in ["lstm", "transformer"] if b in ens["backbone"].unique()]
seed_table = pd.read_csv(results / "metrics_all.csv") if (results / "metrics_all.csv").exists() else None

lines = ["# MarketOracle — results", "",
         f"Test period {ens['date'].min().date()} … {ens['date'].max().date()}, "
         f"{ens[['date', 'stock_id']].drop_duplicates().shape[0]} stock-days, walk-forward folds "
         f"{', '.join(fold_order)}. Seeds per model: {int(ens['n_seeds'].max())} (predictions averaged). "
         f"Return MSE in units of 1e-4 (log-return²). Sharpe is annualised, equal-weight, "
         f"{args.cost_bps:g} bps cost.", ""]


def fmt_table(df: pd.DataFrame, floatfmt: dict) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.get(c, "{}").format(r[c]) for c in cols) + " |")
    return "\n".join(out)


FMT = {"MSE×1e4": "{:.3f}", "zero MSE×1e4": "{:.3f}", "R²oos %": "{:+.2f}", "DA %": "{:.2f}", "IC": "{:+.4f}",
       "Sharpe L/S": "{:+.2f}", "Sharpe long": "{:+.2f}", "Sharpe B&H": "{:+.2f}", "price MAPE %": "{:.3f}",
       "ΔMSE %": "{:+.2f}", "ΔDA pp": "{:+.2f}", "ΔSharpe": "{:+.2f}", "DM stat": "{:+.2f}", "p (1-sided)": "{:.4f}"}


def row(m: dict) -> dict:
    return {"MSE×1e4": m["mse"] * 1e4, "zero MSE×1e4": m["mse_zero"] * 1e4, "R²oos %": m["r2_oos"] * 100,
            "DA %": m["da"] * 100, "IC": m["ic"], "Sharpe L/S": m["sharpe_ls"], "Sharpe long": m["sharpe_long"],
            "Sharpe B&H": m["sharpe_buyhold"], "price MAPE %": m["price_mape"] * 100}


# ---- Baselines ----------------------------------------------------------------------------------
base_rows = []
for v in ["naive", "mean", "ridge", "ridge_news"]:
    g = ens[(ens.variant == v) & (ens.backbone == "baseline")]
    if len(g):
        base_rows.append({"model": LABELS[v], **row(evaluate(g, args.cost_bps))})
for b in backbones:
    g = ens[(ens.variant == "price") & (ens.backbone == b)]
    if len(g):
        base_rows.append({"model": f"Price-only {b.upper()} (main baseline)", **row(evaluate(g, args.cost_bps))})
if base_rows:
    naive = ens[(ens.variant == "naive") & (ens.backbone == "baseline")]
    lines += ["## Baselines", "",
              "The main baseline is the price-only network (same architecture, no news). Naive random walk, "
              "historical mean and Ridge regression are reference floors. DA/Sharpe of the naive forecast are "
              "undefined (it never predicts a direction).", "",
              fmt_table(pd.DataFrame(base_rows), FMT), ""]
    if len(naive):
        dm = []
        for v, b in [("ridge", "baseline"), ("ridge_news", "baseline")] + [(v, b) for b in backbones for v in variants]:
            g = ens[(ens.variant == v) & (ens.backbone == b)]
            m = naive.merge(g, on=["date", "stock_id"], suffixes=("_0", "_1"))
            if m.empty:
                continue
            daily = m.assign(l0=(m.y_0 - m.yhat_0) ** 2, l1=(m.y_0 - m.yhat_1) ** 2).groupby("date")[["l0", "l1"]].mean()
            st, p = diebold_mariano(daily.l0, daily.l1)
            dm.append({"model": LABELS[v] + ("" if b == "baseline" else f" ({b})"), "DM stat": st, "p (1-sided)": p})
        lines += ["Does any model beat the random walk on MSE? (Diebold–Mariano, positive = beats naive)", "",
                  fmt_table(pd.DataFrame(dm), FMT), ""]

# ---- Outcome 1: pooled comparison ---------------------------------------------------------------
lines += ["## Outcome 1 — does news add information beyond prices? (all test periods pooled)", ""]
pooled, dm_rows = [], []
for b in backbones:
    for v in variants:
        g = ens[(ens.variant == v) & (ens.backbone == b)]
        if len(g):
            pooled.append({"backbone": b, "model": LABELS[v], **row(evaluate(g, args.cost_bps))})
    base = ens[(ens.variant == "price") & (ens.backbone == b)]
    for v in [v for v in variants if v != "price"]:
        g = ens[(ens.variant == v) & (ens.backbone == b)]
        m = base.merge(g, on=["date", "stock_id"], suffixes=("_p", "_n"))
        if m.empty:
            continue
        m["l_p"], m["l_n"] = (m.y_p - m.yhat_p) ** 2, (m.y_p - m.yhat_n) ** 2
        daily = m.groupby("date")[["l_p", "l_n"]].mean()
        st, p = diebold_mariano(daily["l_p"], daily["l_n"])
        m["hit_p"] = np.sign(m.yhat_p) == np.sign(m.y_p)
        m["hit_n"] = np.sign(m.yhat_n) == np.sign(m.y_p)
        nz = m.y_p != 0
        b01, b10 = int((m.hit_p & ~m.hit_n)[nz].sum()), int((~m.hit_p & m.hit_n)[nz].sum())
        p_da = stats.binomtest(b10, b01 + b10, 0.5, alternative="greater").pvalue if b01 + b10 else np.nan
        dm_rows.append({"backbone": b, "model vs price-only": LABELS[v], "DM stat": st, "p (1-sided)": p,
                        "McNemar DA p": p_da})
lines += [fmt_table(pd.DataFrame(pooled), FMT), "",
          "Diebold–Mariano test on daily cross-sectional MSE (positive = model beats price-only) and McNemar "
          "test on direction hits:", "",
          fmt_table(pd.DataFrame(dm_rows), {**FMT, "McNemar DA p": "{:.4f}"}), ""]

# ---- Outcome 2: every period -------------------------------------------------------------------
lines += ["## Outcome 2 — is the gain consistent across periods?", "",
          "Per-fold difference news − price-only (seed-ensemble predictions). ΔMSE % < 0 means news is "
          "more accurate.", ""]
per_fold = []
for b in backbones:
    for fold in fold_order:
        mp = ens[(ens.variant == "price") & (ens.backbone == b) & (ens.fold == fold)]
        mn = ens[(ens.variant == "news") & (ens.backbone == b) & (ens.fold == fold)]
        if mp.empty or mn.empty:
            continue
        ep, en = evaluate(mp, args.cost_bps), evaluate(mn, args.cost_bps)
        per_fold.append({"backbone": b, "fold": fold, "ΔMSE %": (en["mse"] / ep["mse"] - 1) * 100,
                         "ΔDA pp": (en["da"] - ep["da"]) * 100, "ΔSharpe": en["sharpe_ls"] - ep["sharpe_ls"],
                         "news MSE×1e4": en["mse"] * 1e4, "price MSE×1e4": ep["mse"] * 1e4,
                         "news DA %": en["da"] * 100, "price DA %": ep["da"] * 100})
pf = pd.DataFrame(per_fold)
if not pf.empty:
    lines += [fmt_table(pf, {**FMT, "news MSE×1e4": "{:.3f}", "price MSE×1e4": "{:.3f}", "news DA %": "{:.2f}",
                             "price DA %": "{:.2f}"}), ""]
    for b in backbones:
        q = pf[pf.backbone == b]
        if q.empty:
            continue
        wins = {k: int(c.sum()) for k, c in
                {"MSE": q["ΔMSE %"] < 0, "DA": q["ΔDA pp"] > 0, "Sharpe": q["ΔSharpe"] > 0}.items()}
        n = len(q)
        sign_p = {k: stats.binomtest(w, n, 0.5, alternative="greater").pvalue for k, w in wins.items()}
        lines.append(f"- **{b}**: news wins MSE in {wins['MSE']}/{n} periods (sign-test p={sign_p['MSE']:.3f}), "
                     f"DA in {wins['DA']}/{n} (p={sign_p['DA']:.3f}), Sharpe in {wins['Sharpe']}/{n} "
                     f"(p={sign_p['Sharpe']:.3f}).")
    lines.append("")

if seed_table is not None and not seed_table.empty:
    lines += ["### Seed variability (mean ± std over seeds, per run before ensembling)", ""]
    agg = (seed_table.groupby(["backbone", "variant", "fold"])
           .agg(mse=("mse", "mean"), mse_sd=("mse", "std"), da=("da", "mean"), da_sd=("da", "std"),
                sharpe=("sharpe_ls", "mean"), sharpe_sd=("sharpe_ls", "std"), seeds=("seed", "nunique"))
           .reset_index())
    agg["MSE×1e4"] = [f"{a * 1e4:.3f} ± {s * 1e4:.3f}" for a, s in zip(agg.mse, agg.mse_sd.fillna(0))]
    agg["DA %"] = [f"{a * 100:.2f} ± {s * 100:.2f}" for a, s in zip(agg.da, agg.da_sd.fillna(0))]
    agg["Sharpe L/S"] = [f"{a:+.2f} ± {s:.2f}" for a, s in zip(agg.sharpe, agg.sharpe_sd.fillna(0))]
    agg["fold"] = pd.Categorical(agg["fold"], fold_order, ordered=True)
    agg = agg.sort_values(["backbone", "fold", "variant"])
    lines += [fmt_table(agg[["backbone", "fold", "variant", "seeds", "MSE×1e4", "DA %", "Sharpe L/S"]], {}), ""]

# ---- Where does news help? by news volume ------------------------------------------------------
lines += ["## Where does news help? (by number of headlines in the past week)", ""]
bucket_rows = []
for b in backbones:
    mp = ens[(ens.variant == "price") & (ens.backbone == b)]
    mn = ens[(ens.variant == "news") & (ens.backbone == b)]
    m = mp.merge(mn[["date", "stock_id", "yhat"]], on=["date", "stock_id"], suffixes=("_p", "_n"))
    if m.empty:
        continue
    m["bucket"] = pd.cut(m.n_news, [-1, 0, 9, 29, 49, 10**6], labels=["0", "1–9", "10–29", "30–49", "50 (cap)"])
    for bk, g in m.groupby("bucket", observed=True):
        mse_p, mse_n = np.mean((g.y - g.yhat_p) ** 2), np.mean((g.y - g.yhat_n) ** 2)
        bucket_rows.append({"backbone": b, "headlines": str(bk), "samples": len(g), "ΔMSE %": (mse_n / mse_p - 1) * 100,
                            "ΔDA pp": ((np.sign(g.yhat_n) == np.sign(g.y)).mean()
                                       - (np.sign(g.yhat_p) == np.sign(g.y)).mean()) * 100})
if bucket_rows:
    lines += [fmt_table(pd.DataFrame(bucket_rows), {**FMT, "samples": "{}"}), ""]

# ---- figures ------------------------------------------------------------------------------------
for b in backbones:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bh = None
    for v in variants:
        g = ens[(ens.variant == v) & (ens.backbone == b)]
        if g.empty:
            continue
        r = daily_portfolio(g, "long_short", args.cost_bps)
        ax.plot(r.index, np.log1p(r).cumsum(), color=COLORS[v], label=LABELS[v], lw=2)
        if bh is None:
            bh = daily_portfolio(g, "buy_hold")
    if bh is not None:
        ax.plot(bh.index, np.log1p(bh).cumsum(), color=C_BH, label="Buy & hold (equal weight)", lw=2)
    for f in cfg["evaluation"]["folds"][1:]:
        ax.axvline(pd.Timestamp(f["test_start"]), color=GRID, lw=1, zorder=0)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_title(f"Cumulative log return of the daily long/short strategy — {b.upper()}", loc="left", color=TEXT)
    ax.set_ylabel("cumulative log return")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(figdir / f"cumulative_return_{b}.png")
    plt.close(fig)

if not pf.empty:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, title in [(axes[0], "ΔMSE %", "Return MSE change vs price-only (%, lower is better)"),
                           (axes[1], "ΔDA pp", "Directional accuracy change (pp, higher is better)")]:
        width = 0.8 / max(len(backbones), 1)
        for i, b in enumerate(backbones):
            q = pf[pf.backbone == b].set_index("fold").reindex(fold_order)
            xs = np.arange(len(fold_order)) + (i - (len(backbones) - 1) / 2) * width
            ax.bar(xs, q[col], width=width * 0.92, color=[C_NEWS, C_EXTRA[1]][i % 2], label=b.upper())
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xticks(range(len(fold_order)), fold_order)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.legend()
    fig.tight_layout()
    fig.savefig(figdir / "per_period_gain.png")
    plt.close(fig)

lines += ["## Figures", "", *[f"![{p.stem}](figures/{p.name})" for p in sorted(figdir.glob("*.png"))], ""]
(results / "report.md").write_text("\n".join(lines), encoding="utf-8")
pd.DataFrame(pooled).to_csv(results / "pooled_metrics.csv", index=False)
pf.to_csv(results / "per_period_delta.csv", index=False)
print("\n".join(lines))

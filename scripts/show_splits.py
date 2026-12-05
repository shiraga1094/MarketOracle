"""Print and draw the train / validation / test split of every walk-forward fold.

    python scripts/show_splits.py          # -> results/splits.csv, results/figures/splits.png
"""
import argparse

import _common  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from marketoracle.config import load_config, resolve
from marketoracle.pipeline import load_bank
from marketoracle.train import fold_split

C = {"train": "#257de0", "validation": "#f47230", "test": "#00b894"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"

ap = argparse.ArgumentParser()
ap.add_argument("--config")
args = ap.parse_args()
cfg = load_config(args.config)
bank = load_bank(cfg, verbose=False)
dates = bank.dates

rows = []
for f in cfg["evaluation"]["folds"]:
    sp = fold_split(bank, f, cfg["evaluation"]["val_months"])
    r = {"fold": f["name"]}
    for k, name in [("train", "train"), ("val", "validation"), ("test", "test")]:
        d = dates[sp[k]]
        r[f"{name}_start"], r[f"{name}_end"] = d.min().date(), d.max().date()
        r[f"{name}_days"], r[f"{name}_samples"] = d.nunique(), len(d)
    rows.append(r)
tab = pd.DataFrame(rows)
results = resolve(cfg, "results")
tab.to_csv(results / "splits.csv", index=False)
with pd.option_context("display.width", 200, "display.max_columns", 20):
    print(tab.to_string(index=False))

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "figure.dpi": 130, "font.size": 9})
fig, ax = plt.subplots(figsize=(11, 3.6))
for i, r in tab.iterrows():
    for name in ["train", "validation", "test"]:
        s, e = pd.Timestamp(r[f"{name}_start"]), pd.Timestamp(r[f"{name}_end"])
        ax.barh(i, (e - s).days + 1, left=s, height=0.6, color=C[name], edgecolor="white", linewidth=2,
                label=name if i == 0 else None)
        ax.text(s + (e - s) / 2, i, f"{r[f'{name}_samples']:,}", ha="center", va="center", color="white", fontsize=8)
ax.set_yticks(range(len(tab)), [f"fold {r.fold}" for r in tab.itertuples()])
ax.invert_yaxis()
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax.grid(axis="x", color=GRID)
ax.set_axisbelow(True)
ax.legend(loc="lower left", ncol=3, frameon=False, bbox_to_anchor=(0, 1.0))
ax.set_title("Walk-forward split (numbers = stock-day samples)", loc="left", color=TEXT, pad=22)
fig.tight_layout()
fig.savefig(results / "figures" / "splits.png")
print(f"saved {results / 'figures' / 'splits.png'}")

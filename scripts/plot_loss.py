"""Loss curves (train vs validation per epoch) for every walk-forward fold.

Both curves are the training objective (scaled MSE of close + open/high/low) measured in eval
mode at the end of each epoch, so they are directly comparable. The dot marks the epoch kept
by early stopping (lowest validation loss).

    python scripts/plot_loss.py                       # LSTM and Transformer, seed 0
    python scripts/plot_loss.py --backbones lstm --seed 2
"""
import argparse

import _common  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from marketoracle.config import load_config, resolve

C = {"price": "#f47230", "news": "#257de0"}
LABEL = {"price": "price only", "news": "news + price"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"

ap = argparse.ArgumentParser()
ap.add_argument("--config")
ap.add_argument("--backbones", nargs="+", default=["lstm", "transformer"])
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
cfg = load_config(args.config)
results = resolve(cfg, "results")
folds = [f["name"] for f in cfg["evaluation"]["folds"]]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID,
                     "axes.axisbelow": True, "figure.dpi": 130, "font.size": 9})

for b in args.backbones:
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    for ax, fold in zip(axes.flat, folds):
        for v in ["price", "news"]:
            f = results / "runs" / f"{v}_{b}" / f"s{args.seed}" / fold / "history.csv"
            if not f.exists():
                continue
            h = pd.read_csv(f)
            ax.plot(h.epoch, h.train_loss, color=C[v], lw=2, ls="--", label=f"{LABEL[v]} — train")
            ax.plot(h.epoch, h.val_loss, color=C[v], lw=2, label=f"{LABEL[v]} — validation")
            best = h.loc[h.val_loss.idxmin()]
            ax.plot(best.epoch, best.val_loss, "o", ms=8, color=C[v], mec="white", mew=2)
        ax.set_title(f"test {fold}", loc="left", color=TEXT)
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss (scaled MSE)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle(f"{b.upper()} loss curves (seed {args.seed}); dot = epoch kept by early stopping",
                 x=0.01, y=0.99, ha="left", color=TEXT)
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    out = results / "figures" / f"loss_curve_{b}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"saved {out}")

"""Render the MarketOracle method architecture as a vector paper figure."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/figures/marketoracle"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "pdf.fonttype": 42, "svg.fonttype": "none",
    "figure.facecolor": "white",
})
fig, ax = plt.subplots(figsize=(13.4, 6.9))
ax.set_xlim(0, 13.4)
ax.set_ylim(0, 6.9)
ax.axis("off")

ink = "#23303b"
muted = "#52606b"
blue = "#e8f0f5"
gold = "#f5eee0"
line = "#8896a1"

def box(x, y, w, h, title, detail="", fill=blue):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.075",
                           linewidth=0.9, edgecolor=line, facecolor=fill)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * (0.61 if detail else 0.5), title,
            ha="center", va="center", color=ink, fontsize=8.6, weight="semibold")
    if detail:
        ax.text(x + w / 2, y + h * 0.28, detail,
                ha="center", va="center", color=muted, fontsize=7.1)
    return (x, y, w, h)

def arrow(a, b, color=ink, style="-|>", lw=1.05):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11,
                                 lw=lw, color=color, connectionstyle="arc3"))

ax.text(0.35, 6.6, "MarketOracle method architecture", fontsize=16, weight="bold", color=ink)
ax.text(0.35, 6.32, "One stock and one decision time", fontsize=9.3, color=muted)

# Daily price branch
box(0.3, 4.75, 2.15, 0.9, "Price history", "Stock + market, 20 days")
box(2.9, 4.75, 1.72, 0.9, "Price embedding", "Day position")
arrow((2.45, 5.2), (2.9, 5.2))

# Headline branch
box(0.3, 2.95, 2.15, 1.0, "Headlines", "Stock matched; timed", gold)
box(2.9, 2.95, 1.72, 1.0, "Frozen FinBERT", "Headline vectors", gold)
box(5.05, 2.95, 1.87, 1.0, "News projection", "Age embedding", gold)
arrow((2.45, 3.45), (2.9, 3.45))
arrow((4.62, 3.45), (5.05, 3.45))

# Attention and pooling
box(5.05, 4.65, 1.87, 1.1, "Cross attention", "Causal price-to-news")
box(7.35, 2.95, 1.85, 1.0, "News pooling", "Recency weighted", gold)
arrow((4.62, 5.2), (5.05, 5.2))
arrow((5.98, 3.95), (5.98, 4.65))
arrow((6.92, 3.45), (7.35, 3.45))
ax.text(5.13, 4.25, "Null news token", color=muted, fontsize=8.1)

# Fusion and temporal model
box(7.35, 4.75, 1.85, 0.9, "Feature fusion", "Price + context + pool")
arrow((6.92, 5.2), (7.35, 5.2))
arrow((8.25, 3.95), (8.25, 4.75))
box(9.62, 4.75, 1.52, 0.9, "Sequence model", "LSTM / Transformer")
box(11.55, 4.75, 1.52, 0.9, "Prediction head", "Next day return")
arrow((9.2, 5.2), (9.62, 5.2))
arrow((11.14, 5.2), (11.55, 5.2))

ax.plot([0.3, 13.05], [2.3, 2.3], color="#c4cbd0", lw=0.8)
ax.text(0.35, 2.02, "Paired experiment", fontsize=11, weight="semibold", color=ink)
box(0.35, 1.32, 2.5, 0.55, "Price only", fill=blue)
box(0.35, 0.62, 2.5, 0.55, "Price + news", fill=gold)
box(4.35, 0.83, 2.45, 0.82, "Six test folds", "Same stocks and targets", "#f1f2f2")
box(8.2, 0.83, 2.0, 0.82, "Paired scores", "MSE, direction, rank", "#f1f2f2")
arrow((2.85, 1.59), (4.35, 1.37))
arrow((2.85, 0.89), (4.35, 1.09))
arrow((6.8, 1.24), (8.2, 1.24))
ax.text(0.35, 0.33, "Training and validation precede each of six chronological test folds.",
        fontsize=8.9, color=muted)
fig.savefig(OUT / "method_architecture.pdf", bbox_inches="tight", pad_inches=0.17)
fig.savefig(OUT / "method_architecture.svg", bbox_inches="tight", pad_inches=0.17)
fig.savefig(OUT / "method_architecture.png", dpi=320, bbox_inches="tight", pad_inches=0.17)
svg = OUT / "method_architecture.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
plt.close(fig)

"""Draw the panda branch method as a vector, paper-style architecture figure.

The illustrated setting is configs/tuned.yaml on panda--add_lstm_and_transformer.
Run from repository root: python scripts/analysis/plot_panda_method.py
"""
from pathlib import Path
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle


OUT = Path("reports/figures/marketoracle")
OUT.mkdir(parents=True, exist_ok=True)

INK = "#1E2633"
GREY = "#728092"
HAIR = "#D5DCE3"
NEWS = "#B16D4B"
NEWS_PALE = "#EAD5CA"
PRICE = "#2E6B8A"
PRICE_PALE = "#B6D2E2"
FUSE = "#62538C"
FUSE_PALE = "#DCD5EA"
GREEN = "#5A816C"

plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(17.8, 6.5), dpi=260)
fig.patch.set_facecolor("white")
ax.set(xlim=(0, 17.8), ylim=(0, 6.5))
ax.axis("off")


def txt(x, y, s, size=9, color=INK, weight="normal", ha="center", **kw):
    ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha,
            va="center", zorder=10, **kw)


def line(points, color=INK, lw=1.35, arrow=False, alpha=1, z=3):
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, alpha=alpha,
                solid_capstyle="round", zorder=z)
    a, b = points[-2:]
    if arrow:
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9,
                                     color=color, lw=lw, alpha=alpha, zorder=z))
    else:
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, alpha=alpha,
                solid_capstyle="round", zorder=z)


def dot(x, y, c, r=.045):
    ax.add_patch(Circle((x, y), r, facecolor=c, edgecolor="none", zorder=6))


def tokens(x, y, color, n=8, h=.34, gap=.17):
    for i in range(n):
        ax.add_patch(Rectangle((x+i*gap, y-h/2), .11, h,
                               facecolor=color, edgecolor="white", lw=.35,
                               alpha=.58+.05*(i%3), zorder=5))


def circ(x, y, r, edge, title, subtitle=None):
    ax.add_patch(Circle((x, y), r, facecolor="white", edgecolor=edge, lw=1.5, zorder=4))
    txt(x, y+.06 if subtitle else y, title, 9.5, INK, "bold")
    if subtitle:
        txt(x, y-.22, subtitle, 7.7, GREY)


# Fine typographic key, with no enclosing stages or panels.
txt(.55, 6.08, "MARKETORACLE", 12.5, INK, "bold", ha="left")
txt(17.35, 6.08, "METHOD OVERVIEW  ·  LSTM / OHLC", 8.5, GREY, ha="right")
ax.plot([.55, 17.35], [5.85, 5.85], color=HAIR, lw=.9)


# News: headline sheets → frozen language encoder → projected, dated tokens.
for i, (dx, dy) in enumerate([(-.13, -.10), (-.06, -.04), (.02, .02)]):
    x, y = .85+dx, 4.62+dy
    ax.add_patch(Polygon([(x,y), (x+.49,y), (x+.49,y+.62), (x,y+.62)],
                         closed=True, facecolor="white", edgecolor=NEWS, lw=.9, zorder=2+i))
    for j, width in enumerate([.29, .34, .24]):
        ax.plot([x+.07, x+.07+width], [y+.47-j*.13]*2,
                color=NEWS_PALE, lw=1.5, zorder=3+i)
txt(1.15, 4.24, "Headlines", 9.5, INK, "bold")
txt(1.15, 3.98, "≤50 · 7 days", 8.0, GREY)
line([(1.55, 4.95), (2.25, 4.95)], NEWS, arrow=True)
circ(2.80, 4.95, .54, NEWS, "FinBERT", "frozen")
txt(2.80, 4.20, "768-d CLS", 8, NEWS)
line([(3.35, 4.95), (3.87, 4.95)], NEWS, arrow=True)
ax.add_patch(Circle((4.18, 4.95), .27, facecolor="white", edgecolor=NEWS, lw=1.3, zorder=4))
txt(4.18, 4.95, "P", 10, NEWS, "bold")
txt(4.18, 4.35, "LN + Linear", 8.4, GREY)
line([(4.45, 4.95), (5.08, 4.95)], NEWS, arrow=True)
# Small age-clock glyph, feeding an additive node.
ax.add_patch(Circle((5.28, 5.43), .19, facecolor="white", edgecolor=NEWS, lw=1.1))
line([(5.28, 5.43), (5.28, 5.53)], NEWS, .9)
line([(5.28, 5.43), (5.38, 5.39)], NEWS, .9)
line([(5.28, 5.24), (5.28, 5.05)], NEWS, 1.05, arrow=True)
txt(5.66, 5.43, "age", 8, NEWS, ha="left")
ax.add_patch(Circle((5.28, 4.95), .095, facecolor="white", edgecolor=NEWS, lw=1.1, zorder=5))
line([(5.38, 4.95), (5.78, 4.95)], NEWS, arrow=True)
tokens(5.90, 4.95, NEWS, n=9)
txt(6.61, 4.40, "news tokens", 8.3, NEWS)


# Price: mini OHLCV sequence → learned projection and day positions.
base_x = .67
for i, (lo, hi, body_lo, body_hi) in enumerate([
    (1.42,1.99,1.56,1.81), (1.53,2.17,1.66,2.00), (1.48,2.08,1.57,1.87),
    (1.71,2.30,1.86,2.16), (1.83,2.48,1.98,2.32), (1.94,2.39,2.02,2.26)
]):
    x = base_x+i*.18
    c = GREEN if i in (0,3) else PRICE
    line([(x, lo), (x, hi)], c, 1.1)
    ax.add_patch(Rectangle((x-.045, body_lo), .09, body_hi-body_lo,
                           facecolor=c, edgecolor=c, lw=.5))
txt(1.15, 1.13, "Stock series", 9.5, INK, "bold")
txt(1.15, .87, "20 trading days", 8.0, GREY)
line([(1.80, 1.90), (2.25, 1.90)], PRICE, arrow=True)
circ(2.80, 1.90, .54, PRICE, "Linear")
line([(3.35, 1.90), (4.63, 1.90)], PRICE, arrow=True)
# Day-position encoding, drawn as a short waveform rather than a box.
xx = [4.36+i*.043 for i in range(22)]
yy = [2.40 + .10*math.sin(i*.55) for i in range(22)]
ax.plot(xx, yy, color=PRICE, lw=1.2)
line([(4.83, 2.35), (4.83, 2.00)], PRICE, 1.05, arrow=True)
ax.add_patch(Circle((4.83, 1.90), .095, facecolor="white", edgecolor=PRICE, lw=1.1, zorder=5))
txt(4.82, 2.70, "day position", 8.0, PRICE)
line([(4.93, 1.90), (5.78, 1.90)], PRICE, arrow=True)
tokens(5.90, 1.90, PRICE, n=9)
txt(6.61, 1.35, "price tokens", 8.3, PRICE)


# Central attention field: visible purple cells, unavailable pairs left blank.
txt(9.18, 5.35, "CAUSAL CROSS-ATTENTION", 9.4, INK, "bold")
mx, my, cell = 8.56, 2.74, .235
for row in range(7):
    for col in range(7):
        allowed = col <= row
        if allowed:
            ax.add_patch(Rectangle((mx+col*cell, my+row*cell), cell-.028, cell-.028,
                                   facecolor=FUSE, edgecolor="none",
                                   alpha=.30+.10*((row+2*col)%4), zorder=4))
        else:
            ax.add_patch(Rectangle((mx+col*cell, my+row*cell), cell-.028, cell-.028,
                                   facecolor="#EDF0F3", edgecolor="none", zorder=4))
txt(9.32, 2.49, "publication-time mask", 8.0, GREY)
txt(9.32, 2.22, "+ learnable null key", 7.7, GREY)
line([(7.42, 4.95), (7.78, 4.95), (8.30, 4.35)], NEWS, arrow=True)
txt(7.91, 5.13, "K,V", 8.3, NEWS, "bold")
line([(7.42, 1.90), (7.78, 1.90), (8.30, 3.03)], PRICE, arrow=True)
txt(7.97, 2.02, "Q", 8.3, PRICE, "bold")
line([(10.21, 3.65), (10.75, 3.65)], FUSE, arrow=True)
tokens(10.87, 3.65, FUSE, n=4, h=.26, gap=.15)
txt(11.13, 3.28, "context", 8.1, FUSE)
txt(11.72, 4.00, "+ residual / LN", 7.7, GREY, ha="left")


# The actual three-way concat, represented by three coloured strands converging.
line([(7.42, 4.95), (10.90, 4.95)], NEWS, 1.25)
dot(7.42, 4.95, NEWS)
tokens(11.01, 4.95, NEWS, n=4, h=.25, gap=.15)
txt(11.30, 5.25, "mean pool", 8.0, NEWS)
line([(7.42, 1.90), (10.90, 1.90)], PRICE, 1.25)
dot(7.42, 1.90, PRICE)
tokens(11.01, 1.90, PRICE, n=4, h=.25, gap=.15)
txt(11.28, 1.52, "price", 8.0, PRICE)
line([(11.60, 4.95), (12.27, 4.95), (12.77, 3.68)], NEWS, 1.25)
line([(11.47, 3.65), (12.77, 3.65)], FUSE, 1.25)
line([(11.60, 1.90), (12.27, 1.90), (12.77, 3.62)], PRICE, 1.25)
ax.add_patch(Circle((12.82, 3.65), .15, facecolor="white", edgecolor=FUSE, lw=1.4, zorder=6))
tokens(13.14, 3.65, FUSE, n=5, h=.37, gap=.15)
txt(13.50, 3.02, "concat · W × 3d", 8.2, FUSE)
line([(12.97, 3.65), (13.10, 3.65)], FUSE, arrow=True)


# Sequence model depicted as recurrent states; MLP as a small connected graph.
line([(13.91, 3.65), (14.12, 3.65)], INK, arrow=True)
for i, x in enumerate([14.39, 14.88, 15.37]):
    ax.add_patch(Circle((x, 3.65), .21, facecolor="white", edgecolor=INK, lw=1.25, zorder=4))
    txt(x, 3.65, ["h₁", "hⱼ", "h₂₀"][i], 8.1, INK)
    if i < 2:
        line([(x+.22, 3.65), (x+.27, 3.65)], INK, 1.1, arrow=True)
txt(14.88, 4.25, "LSTM", 9.5, INK, "bold")
txt(14.88, 3.02, "1 layer · 20 steps", 8.0, GREY)
line([(15.59, 3.65), (15.91, 3.65)], INK, arrow=True)
for x, ys in [(16.08, [3.38, 3.65, 3.92]), (16.43, [3.48, 3.82])]:
    for y in ys:
        ax.add_patch(Circle((x,y), .055, facecolor="white", edgecolor=INK, lw=.9, zorder=5))
for y1 in [3.38, 3.65, 3.92]:
    for y2 in [3.48, 3.82]:
        line([(16.14,y1), (16.37,y2)], GREY, .5, alpha=.65, z=2)
txt(16.27, 4.25, "MLP", 9.5, INK, "bold")
line([(16.50, 3.65), (16.85, 3.65)], INK, arrow=True)

# A candle for the constrained OHLC output.
line([(17.18, 3.24), (17.18, 4.07)], GREEN, 1.45)
ax.add_patch(Rectangle((17.03, 3.47), .30, .37, facecolor=GREEN, edgecolor=GREEN, lw=.5))
txt(17.18, 4.35, "NEXT DAY", 8.4, INK, "bold")
txt(17.18, 2.91, "O H L C", 8.4, GREEN, "bold")


# Minimal paper-style figure key; the text does not repeat the diagram.
ax.plot([.55, 17.35], [.43, .43], color=HAIR, lw=.9)
txt(.55, .19, "W = 20   ·   K ≤ 50   ·   d = 64", 8.0, GREY, ha="left")
txt(17.35, .19, "headline CLS  →  causal fusion  →  next-day OHLC", 8.0, GREY, ha="right")

fig.subplots_adjust(left=.008, right=.992, bottom=.035, top=.99)
for ext in ("svg", "pdf", "png"):
    fig.savefig(OUT / f"panda_method_architecture.{ext}", bbox_inches="tight", pad_inches=.07,
                dpi=300 if ext == "png" else None)
plt.close(fig)

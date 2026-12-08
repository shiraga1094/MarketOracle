"""Adoption decision for one round, from VALIDATION columns only (rule fixed before the run, see SPEC.md).

Every run is paired with the reference run of the same (variant, backbone, seed, fold); the score is
val_mse / val_mse_naive (validation MSE of the raw next-day return relative to the naive forecast).
Test columns are never read.

Rule (r01 style, extended for a change that affects both variants):
  1. news:  mean ratio(ours) < mean ratio(ref)  AND  ours better in >= --min-wins of the pairs
  2. --gap: mean over pairs of [ratio(news) - ratio(price)] is lower in ours than in the reference
            (news gains more over price-only than before; both variants trained in this round)
  price vs its reference is reported, not part of the rule.

    python scripts/decide_validation.py --ours results_r02 --ref <r00 results> --min-wins 40 --gap
"""
import argparse
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--ours", required=True)
ap.add_argument("--ref", required=True)
ap.add_argument("--min-wins", type=int, default=40)
ap.add_argument("--gap", action="store_true", help="also require a larger news-over-price validation gain")
args = ap.parse_args()
ours, ref = Path(args.ours), Path(args.ref)

VAL = ["variant", "backbone", "seed", "fold", "val_mse", "val_mse_naive"]   # the only columns read
key = ["backbone", "seed", "fold"]


def load(d):
    t = pd.read_csv(d / "metrics_all.csv", usecols=VAL)
    t = t[t["variant"].isin(["news", "price"])].copy()
    t["ratio"] = t["val_mse"] / t["val_mse_naive"]
    return t


a, b = load(ours), load(ref)
lines = ["# Validation decision", ""]
res = {}
for v in ["news", "price"]:
    m = a[a.variant == v].merge(b[b.variant == v], on=key, suffixes=("_ours", "_ref"))
    assert len(m) == (a.variant == v).sum() == (b.variant == v).sum() == 60, f"{v}: unpaired runs"
    assert (m["val_mse_naive_ours"] == m["val_mse_naive_ref"]).all(), "validation targets differ"
    wins = int((m.ratio_ours < m.ratio_ref).sum())
    res[v] = (m.ratio_ours.mean(), m.ratio_ref.mean(), wins)
    lines.append(f"- {v}: mean val MSE/naive ours {res[v][0]:.5f}, reference {res[v][1]:.5f} "
                 f"({(res[v][0] / res[v][1] - 1) * 100:+.3f} %), ours better in {wins}/{len(m)} pairs")


def gap(t):
    g = t[t.variant == "news"].merge(t[t.variant == "price"], on=key, suffixes=("_n", "_p"))
    assert len(g) == 60
    return g.assign(gap=g.ratio_n - g.ratio_p)[key + ["gap"]]


ga, gb = gap(a), gap(b)
gm = ga.merge(gb, on=key, suffixes=("_ours", "_ref"))
lines.append(f"- news - price gap (mean ratio difference, < 0 = news better): ours {gm.gap_ours.mean() * 100:+.3f} %, "
             f"reference {gm.gap_ref.mean() * 100:+.3f} %; news better than price in "
             f"{int((gm.gap_ours < 0).sum())}/60 pairs (reference {int((gm.gap_ref < 0).sum())}/60)")

ok_news = res["news"][0] < res["news"][1] and res["news"][2] >= args.min_wins
ok_gap = gm.gap_ours.mean() < gm.gap_ref.mean()
adopt = ok_news and (ok_gap or not args.gap)
lines += ["", f"- rule 1 (news better than reference news, >= {args.min_wins}/60): {ok_news}"]
if args.gap:
    lines.append(f"- rule 2 (news-over-price gap larger than in the reference): {ok_gap}")
lines += [f"- **DECISION: {'ADOPT' if adopt else 'REJECT'}**", "",
          "| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |", "|---|---|---|---|---|---|"]
for v in ["news", "price"]:
    m = a[a.variant == v].merge(b[b.variant == v], on=key, suffixes=("_ours", "_ref"))
    for (bb, f), g in m.groupby(["backbone", "fold"]):
        lines.append(f"| {v} | {bb} | {f} | {g.ratio_ours.mean():.5f} | {g.ratio_ref.mean():.5f} | "
                     f"{int((g.ratio_ours < g.ratio_ref).sum())}/{len(g)} |")
(ours / "val_decision.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))

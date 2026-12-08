"""Round 0 check: compare our reproduction with the teammate's results_tuned (same config, our data copy).

    python scripts/compare_reference.py --ours <results dir> --ref <results_tuned dir>   # -> <ours>/compare_vs_reference.md

Checks (tolerances from SPEC.md):
  A. data: per-fold n / n_train / n_val equal; naive and historical-mean MSE equal (rel. diff < 1e-4);
     ridge MSE rel. diff < 0.5 % (ridge also uses the candle/volume features, which come from yfinance).
  B. models: pooled seed-ensemble MSE x1e4 of price/news x lstm/transformer within +-0.03 of the reference.
"""
import argparse
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--ours", required=True)
ap.add_argument("--ref", required=True)
args = ap.parse_args()
ours, ref = Path(args.ours), Path(args.ref)

key = ["variant", "backbone", "seed", "fold"]
cols = ["n", "n_train", "n_val", "mse", "da", "sharpe_ls"]
a = pd.read_csv(ours / "metrics_all.csv")
b = pd.read_csv(ref / "metrics_all.csv")
m = b[key + cols].merge(a[key + cols], on=key, how="left", suffixes=("_ref", "_ours"))

lines = ["# Round 0 — reproduction vs teammate (results_tuned)", ""]

# A. data identity
base = m[m["backbone"] == "baseline"].copy()
base["rel_diff_%"] = (base["mse_ours"] / base["mse_ref"] - 1) * 100
cnt_ok = bool((m["n_ref"] == m["n_ours"]).all() and (m["n_train_ref"].fillna(-1) == m["n_train_ours"].fillna(-1)).all()
              and (m["n_val_ref"].fillna(-1) == m["n_val_ours"].fillna(-1)).all())
nm = base[base["variant"].isin(["naive", "mean"])]
nm_ok = bool((nm["rel_diff_%"].abs() < 1e-2).all())
rd_ok = bool((base.loc[base["variant"] == "ridge", "rel_diff_%"].abs() < 0.5).all())
lines += ["## A. Same data?", "",
          f"- sample counts (n, n_train, n_val) identical in every run: **{cnt_ok}**",
          f"- naive / historical-mean MSE identical (|rel diff| < 0.01 %): **{nm_ok}**",
          f"- ridge MSE within 0.5 %: **{rd_ok}**", "",
          "| baseline | fold | n ref | n ours | MSE×1e4 ref | MSE×1e4 ours | rel diff % |", "|---|---|---|---|---|---|---|"]
for _, r in base.sort_values(["variant", "fold"]).iterrows():
    lines.append(f"| {r['variant']} | {r['fold']} | {r['n_ref']:.0f} | {r['n_ours']:.0f} | {r['mse_ref'] * 1e4:.4f} | "
                 f"{r['mse_ours'] * 1e4:.4f} | {r['rel_diff_%']:+.4f} |")

# B. pooled seed-ensemble metrics (from analyze.py)
pa = pd.read_csv(ours / "pooled_metrics.csv")
pb = pd.read_csv(ref / "pooled_metrics.csv")
p = pb.merge(pa, on=["backbone", "model"], how="left", suffixes=(" ref", " ours"))
p["Δ MSE×1e4"] = p["MSE×1e4 ours"] - p["MSE×1e4 ref"]
ok = bool((p["Δ MSE×1e4"].abs() <= 0.03).all())
lines += ["", "## B. Same models? (pooled, 5-seed ensemble)", "",
          f"- every |Δ MSE×1e4| ≤ 0.03: **{ok}**", "",
          "| backbone | model | MSE×1e4 ref | MSE×1e4 ours | Δ | DA % ref | DA % ours | Sharpe L/S ref | Sharpe L/S ours |",
          "|---|---|---|---|---|---|---|---|---|"]
for _, r in p.iterrows():
    lines.append(f"| {r['backbone']} | {r['model']} | {r['MSE×1e4 ref']:.3f} | {r['MSE×1e4 ours']:.3f} | "
                 f"{r['Δ MSE×1e4']:+.3f} | {r['DA % ref']:.2f} | {r['DA % ours']:.2f} | "
                 f"{r['Sharpe L/S ref']:+.2f} | {r['Sharpe L/S ours']:+.2f} |")

# per-fold seed means of the neural runs
nn_ = m[m["backbone"] != "baseline"].groupby(["variant", "backbone", "fold"])[["mse_ref", "mse_ours"]].mean() * 1e4
nn_["Δ"] = nn_["mse_ours"] - nn_["mse_ref"]
lines += ["", "## Per-fold seed-mean MSE×1e4 (neural runs)", "", "```", nn_.round(4).to_string(), "```"]
lines += ["", "DM p-values: compare the 'Outcome 1' tables of the two report.md files."]
(ours / "compare_vs_reference.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines[:12]))
print(f"A counts={cnt_ok} naive/mean={nm_ok} ridge={rd_ok} | B pooled={ok}")

"""Extra test readout (after the decision; not used for adoption): open(t+1) -> close(t+1) direction and IC.
r06 decides before the open of t+1, so close(t)->close(t+1) DA / Sharpe assume an entry it cannot make.
Seed-ensembled close predictions vs y_oc = log(close_t1 / open_t1) (rows with a valid open only).

    python scripts/extra_open_close.py --runs <results>/runs [<other results>/runs ...] --out extra.md
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
lines = ["# open(t+1) -> close(t+1) readout (test, seed-ensembled)", "",
         "| runs dir | model | n | DA vs open->close % | mean daily rank IC |", "|---|---|---|---|---|"]
for rd in args.runs:
    for vb in ["price_lstm", "news_lstm", "price_transformer", "news_transformer"]:
        fs = sorted(Path(rd, vb).glob("s*/*/predictions.csv"))
        if not fs:
            continue
        p = pd.concat([pd.read_csv(f, dtype={"stock_id": str}) for f in fs])
        e = p.groupby(["date", "stock_id"], as_index=False).agg(yhat=("yhat", "mean"), o=("open_t1", "first"), c=("close_t1", "first"))
        e = e[np.isfinite(e.o) & (e.o > 0)]
        e["yoc"] = np.log(e.c / e.o)
        nz = e.yoc != 0
        da = np.mean(np.sign(e.yhat[nz]) == np.sign(e.yoc[nz])) * 100
        ic = e.groupby("date").apply(lambda g: g.yhat.rank().corr(g.yoc.rank()), include_groups=False).mean()
        lines.append(f"| {rd} | {vb} | {len(e)} | {da:.2f} | {ic:+.4f} |")
Path(args.out).write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))

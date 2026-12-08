import os
# 2026H2 test, 20-seed ensemble: where do the large predictions come from (r10 vs r25, LSTM)?
import glob
import numpy as np
import pandas as pd

E = os.environ.get("PL_EXP", "outputs")
SRC = {"r10": f"{E}/c10_seeds20/results_c10_r10/runs", "r25": f"{E}/c25_seeds20/results_r25/runs"}
ens = {}
for k, d in SRC.items():
    ps = [pd.read_csv(p) for p in sorted(glob.glob(f"{d}/news_lstm/s*/2026H2/predictions.csv"))]
    m = ps[0][["date", "stock_id", "y", "n_news"]].copy()
    m["yhat"] = np.mean([p["yhat"].to_numpy() for p in ps], axis=0)
    ens[k] = m
m = ens["r10"].rename(columns={"yhat": "r10"}).merge(ens["r25"][["date", "stock_id", "yhat"]].rename(columns={"yhat": "r25"}),
                                                      on=["date", "stock_id"])
m["date"] = pd.to_datetime(m["date"])
for k in ["r10", "r25"]:
    m[f"se_{k}"] = (m[k] - m.y) ** 2
print("rows", len(m), "dates", m.date.nunique())
print("\nmonthly: std yhat x1e3 (r10, r25), y std, MSE x1e4 (r10, r25)")
g = m.groupby(m.date.dt.to_period("M"))
print(pd.DataFrame({"std_r10": g.r10.std() * 1e3, "std_r25": g.r25.std() * 1e3, "y_std": g.y.std() * 1e3,
                    "mse_r10": g.se_r10.mean() * 1e4, "mse_r25": g.se_r25.mean() * 1e4}).round(2))
print("\nby stock: top 8 by extra squared error of r25 over r10 (sum x1e4)")
s = m.groupby("stock_id").agg(extra=("se_r25", "sum"), base=("se_r10", "sum"), std_r10=("r10", "std"), std_r25=("r25", "std"))
s["extra"] = (s.extra - s.base) * 1e4
print(s.sort_values("extra", ascending=False).head(8).round(3))
print("\ntop 10 days by extra squared error (sum over stocks x1e4) and mean yhat / y that day")
d = m.groupby("date").agg(se25=("se_r25", "sum"), se10=("se_r10", "sum"), r10=("r10", "mean"), r25=("r25", "mean"), y=("y", "mean"))
d["extra"] = (d.se25 - d.se10) * 1e4
print(d.sort_values("extra", ascending=False).head(10)[["extra", "r10", "r25", "y"]].round(4))
print("\nshare of total extra error from top 10 days:",
      round(d.sort_values("extra", ascending=False).head(10).extra.sum() / d.extra.sum(), 2))

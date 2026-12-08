import os
# How good is 52 % DA? Baselines on the same test rows (y != 0), 20-seed ensembles of r10 / r25 (LSTM):
# share of up days, DA of "always up" / "always down", DA of "same sign as today's return", and DA of the
# cross-sectional part (each day: prediction minus that day's mean prediction vs return minus that day's mean return).
import glob
import numpy as np
import pandas as pd

E = os.environ.get("PL_EXP", "outputs")
FOLDS = ["2024H1", "2024H2", "2025H1", "2025H2", "2026H1", "2026H2"]


def ens(d, v="news", bb="lstm"):
    out = []
    for f in FOLDS:
        ps = [pd.read_csv(p) for p in sorted(glob.glob(f"{d}/{v}_{bb}/s*/{f}/predictions.csv"))]
        m = ps[0][["date", "stock_id", "y", "close_t"]].copy()
        m["yhat"] = np.mean([p["yhat"].to_numpy() for p in ps], axis=0)
        m["fold"] = f
        out.append(m)
    return pd.concat(out, ignore_index=True)


r10 = ens(f"{E}/c10_seeds20/results_c10_r10/runs")
r25 = ens(f"{E}/c25_seeds20/results_r25/runs")
pr = ens(f"{E}/c10_seeds20/results_c10_r10/runs", "price")
ok = r10.y != 0
y = r10.y[ok]
print(f"test rows {ok.sum()}, up share {(y > 0).mean() * 100:.2f} %")
print(f"always up DA {(y > 0).mean() * 100:.2f}, always down {(y < 0).mean() * 100:.2f}")
for f in FOLDS:
    yy = r10.y[ok & (r10.fold == f)]
    print(f"  {f}: up share {(yy > 0).mean() * 100:.1f}")
for k, m in [("price", pr), ("r10", r10), ("r25", r25)]:
    m = m[ok].copy()
    da = (np.sign(m.yhat) == np.sign(m.y)).mean() * 100
    up = (m.yhat > 0).mean() * 100
    m["yd"] = m.y - m.groupby("date").y.transform("mean")
    m["pd"] = m.yhat - m.groupby("date").yhat.transform("mean")
    da_x = (np.sign(m.pd) == np.sign(m.yd)).mean() * 100
    day = m.groupby("date").agg(y=("y", "mean"), p=("yhat", "mean"))
    da_day = (np.sign(day.p) == np.sign(day.y)).mean() * 100
    print(f"{k:5s}: DA {da:.2f} | predicts up {up:.1f} % of rows | cross-sectional DA (vs that day's mean) {da_x:.2f} "
          f"| market-direction DA (day mean pred vs day mean return, {len(day)} days) {da_day:.2f}")

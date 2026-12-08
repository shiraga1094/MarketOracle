# Per test period (half-year): how much fresh news, and how strongly its tone relates to next-day return.
# r10 data: cutoff 09:00 next day, weight 0.5^(age_days/0.25), only headlines of the last window day (pos == 19).
import pickle, glob, numpy as np, pandas as pd
b = pickle.load(open(glob.glob("processed/bank_*.pkl")[0], "rb"))
p = b.panel
dates = pd.to_datetime(np.asarray(p.dates))
age = np.load(glob.glob("processed/age_days_*.npy")[0])
tone = np.load("processed/news_emb_yiyanghkust__finbert-tone-chinese_cls_64_tone.npy")
score = tone[:, 1] - tone[:, 2]           # positive - negative

ids, pos = b.news_ids, b.news_pos
last = (ids >= 0) & (pos == 19)
w = np.where(last, 0.5 ** (np.clip(age, 0, None) / 0.25), 0.0)
s = np.where(last, score[np.clip(ids, 0, None)], 0.0)
wsum = w.sum(1)
wtone = np.where(wsum > 0, (w * s).sum(1) / np.maximum(wsum, 1e-12), 0.0)
n24 = (last & (age < 1)).sum(1)
n_last = last.sum(1)

d = dates[b.t_idx]
y = b.y
mkt = pd.Series(y).groupby(np.asarray(b.t_idx)).transform("mean").values
ex = y - mkt
df = pd.DataFrame(dict(d=d, y=y, ex=ex, wtone=wtone, wsum=wsum, n24=n24, n_last=n_last))
df["per"] = df.d.dt.year.astype(str) + np.where(df.d.dt.month <= 6, "H1", "H2")
rows = []
for per, g in df[df.d >= "2024-01-01"].groupby("per"):
    h = g[g.wsum > 0]
    rows.append(dict(period=per, n=len(g),
                     news_per_sample=g.n_last.mean(), within24h=g.n24.mean(),
                     frac_with_24h=(g.n24 > 0).mean(),
                     eff_weight=g.wsum.mean(),
                     ret_std_pct=g.y.std() * 100,
                     corr_tone_ret=np.corrcoef(h.wtone, h.y)[0, 1],
                     corr_tone_excess=np.corrcoef(h.wtone, h.ex)[0, 1]))
out = pd.DataFrame(rows).round(4)
print(out.to_string(index=False))

import os
PL_HOME = os.environ.get("PL_HOME", os.path.expanduser("~/PL_Final"))  # original server layout: $PL_HOME/exp/<experiment> clones
"""r06 pre-run check (CPU, writes nothing): the next-open news cutoff, built in memory from r00's bank panel.
Test: no headline used for decision day t (prediction before the open of t+1) has ts >= 09:00 of t+1,
neither its shifted ts nor its raw ts; causal positions and ages are consistent with the per-day cutoffs."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, f"{PL_HOME}/exp/r06_next_open")
from marketoracle.config import load_config
from marketoracle.data.dataset import build_samples, news_cutoffs
from marketoracle.data.news import NewsIndex
from marketoracle.pipeline import load_bank, shift_hour_rounded

c0 = load_config(f"{PL_HOME}/exp/r00_baseline/configs/r00.yaml")
c6 = load_config(f"{PL_HOME}/exp/r06_next_open/configs/r06.yaml")
b0 = load_bank(c0, verbose=False)                                   # r00 cache, read only
news = shift_hour_rounded(pd.read_pickle(f"{PL_HOME}/data/processed/news.pkl"))
st = news[(news.stock_id != "MKT") & (news.ts_raw <= "2026-11-06 13:30")]
print(f"exact-hour / date-only stamps shifted to end of next day: {(st.ts != st.ts_raw).mean() * 100:.1f} % of stock headlines")
d = c6["data"]
b6 = build_samples(b0.panel, NewsIndex(news, news["text_id"].to_numpy()), d["window"], d["news_days"], d["max_news"],
                   d["close_time"], start=c6["evaluation"]["first_data_day"], include_market=d["include_market_news"],
                   cutoff_mode=d["news_cutoff"], open_time=d["open_time"])
same = len(b0) == len(b6) and all(np.array_equal(getattr(b0, k), getattr(b6, k), equal_nan=True) for k in ["x", "y", "y_ohlc", "t_idx", "s_idx"])
print(f"samples r00 {len(b0)} / r06 {len(b6)}; x, y, y_ohlc, t_idx, s_idx identical: {same}")

cut = news_cutoffs(b6.panel.dates, d["close_time"], d["news_cutoff"], d["open_time"])
dates = b6.panel.dates
assert (cut[:-1] == (dates[1:] + pd.Timedelta(hours=9)).to_numpy("datetime64[s]").astype(np.int64)).all()
S, K = b6.news_ids.shape
i, k = np.nonzero(b6.news_ids >= 0)
used = pd.DataFrame({"stock_id": np.asarray(b6.panel.stock_ids)[b6.s_idx[i]], "text_id": b6.news_ids[i, k],
                     "t": b6.t_idx[i], "age": b6.news_age[i, k], "pos": b6.news_pos[i, k]})
key = news[["stock_id", "text_id", "ts", "ts_raw"]].drop_duplicates(["stock_id", "text_id"])
used = used.merge(key, on=["stock_id", "text_id"], how="left")
assert used.ts.notna().all()
ts = used.ts.to_numpy("datetime64[s]").astype(np.int64)
raw = used.ts_raw.to_numpy("datetime64[s]").astype(np.int64)
ct = cut[used.t.to_numpy()]
W = d["window"]
j = used.t.to_numpy() - W + 1 + used.pos.to_numpy()                 # panel day whose token first sees the item
ok_cut = (ts < ct).all() and (raw < ct).all()
ok_pos = (cut[j] >= ts).all() and ((used.pos.to_numpy() == 0) | (cut[np.maximum(j - 1, 0)] < ts)).all()
ok_age = (used.age.to_numpy() == np.clip((ct - ts) // 86400, 0, d["news_days"] - 1)).all()
ok_win = ((ct - ts) <= d["news_days"] * 86400).all()
print(f"TEST no used headline at/after 09:00 of t+1 (shifted and raw ts): {ok_cut}; causal pos consistent: {ok_pos}; "
      f"age consistent: {ok_age}; within 7-day window: {ok_win}")
close_t = (dates[used.t.to_numpy()] + pd.Timedelta(hours=13, minutes=30)).to_numpy("datetime64[s]").astype(np.int64)
print(f"used items published after the 13:30 close of t (newly usable vs r00): {(ts > close_t).mean() * 100:.1f} %")
c0n, c6n = b0.news_count(), b6.news_count()
print(f"headlines per sample {c0n.mean():.1f} -> {c6n.mean():.1f}; zero-news {np.mean(c0n == 0) * 100:.1f} % -> "
      f"{np.mean(c6n == 0) * 100:.1f} %; at cap 50 {np.mean(c0n == 50) * 100:.1f} % -> {np.mean(c6n == 50) * 100:.1f} %")
assert ok_cut and ok_pos and ok_age and ok_win and same
print("ALL OK")

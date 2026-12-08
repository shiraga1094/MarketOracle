import os
PL_HOME = os.environ.get("PL_HOME", os.path.expanduser("~/PL_Final"))  # original server layout: $PL_HOME/exp/<experiment> clones
"""r07 pre-run check (CPU, writes nothing): news_days=1 under the next_open cutoff keeps exactly the r06
headlines of age 0. Builds the r07 bank in memory from r06's cached bank panel (r06 cache read only) and
compares row by row: r07 ids/pos == r06 ids/pos restricted to age==0 (same order), r07 age all 0."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, f"{PL_HOME}/exp/r07_news_1d")
from marketoracle.config import load_config
from marketoracle.data.dataset import build_samples
from marketoracle.data.news import NewsIndex
from marketoracle.pipeline import load_bank, shift_hour_rounded

c6 = load_config(f"{PL_HOME}/exp/r06_next_open/configs/r06.yaml")
c7 = load_config(f"{PL_HOME}/exp/r07_news_1d/configs/r07.yaml")
b6 = load_bank(c6, verbose=False)                                   # r06 cache, read only
news = shift_hour_rounded(pd.read_pickle(f"{PL_HOME}/data/processed/news.pkl"))
d = c7["data"]
b7 = build_samples(b6.panel, NewsIndex(news, news["text_id"].to_numpy()), d["window"], d["news_days"], d["max_news"],
                   d["close_time"], start=c7["evaluation"]["first_data_day"], include_market=d["include_market_news"],
                   cutoff_mode=d["news_cutoff"], open_time=d["open_time"])
same = len(b6) == len(b7) and all(np.array_equal(getattr(b6, k), getattr(b7, k), equal_nan=True) for k in ["x", "y", "y_ohlc", "t_idx", "s_idx"])
print(f"samples r06 {len(b6)} / r07 {len(b7)}; x, y, y_ohlc, t_idx, s_idx identical: {same}")

keep = (b6.news_ids >= 0) & (b6.news_age == 0)
ok = True
for r in range(len(b6)):
    m = keep[r]; k = int(m.sum())
    if not (np.array_equal(b7.news_ids[r, :k], b6.news_ids[r][m]) and (b7.news_ids[r, k:] == -1).all()
            and np.array_equal(b7.news_pos[r, :k], b6.news_pos[r][m]) and (b7.news_age[r] == 0).all()):
        ok = False; print("row mismatch", r); break
print(f"TEST r07 headlines == r06 headlines with age 0 (ids, order, pos), r07 age all 0: {ok}")
c6n, c7n = b6.news_count(), b7.news_count()
print(f"samples with >=1 headline: r06 {np.sum(c6n > 0)} ({np.mean(c6n > 0) * 100:.1f} %) -> r07 {np.sum(c7n > 0)} ({np.mean(c7n > 0) * 100:.1f} %)")
print(f"headlines per sample {c6n.mean():.2f} -> {c7n.mean():.2f}; at cap 50 {np.mean(c6n == 50) * 100:.2f} % -> {np.mean(c7n == 50) * 100:.2f} %")
assert ok and same
print("ALL OK")

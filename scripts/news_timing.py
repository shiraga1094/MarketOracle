"""When do headlines arrive, and which part of the next-day return do they relate to?

1. Arrival time of every headline (Taipei time) relative to the trading session.
2. Daily cross-sectional rank correlation (IC) between the mean FinBERT tone (P(pos) - P(neg)) of a
   stock's headlines in a time bucket and the stock's return in a later period:
     before_close  (13:30 t-1, 13:30 t]   -> what the model can use for the close(t) -> close(t+1) forecast
     after_close   (13:30 t, 09:00 t+1]   -> published after the decision time, before the next open
     date_only     headlines without a time of day (dated t, moved to 23:59 t)
   returns: same_day = close(t-1) -> close(t), gap = close(t) -> open(t+1),
            intraday = open(t+1) -> close(t+1), next_day = close(t) -> close(t+1).
   A non-zero IC with "next_day" for "before_close" would be usable signal; the after-close rows show
   how much of the move the close-time forecast can not see.

    python scripts/news_timing.py
    python scripts/news_timing.py --compare-body   # headline tone vs "headline + body" tone, on the
                                                   # headlines that have a fetched body (encode_bodies.py)
"""
import argparse

import _common  # noqa: F401
import numpy as np
import pandas as pd

from marketoracle.config import load_config, resolve
from marketoracle.pipeline import _emb_name, load_bank

ap = argparse.ArgumentParser()
ap.add_argument("--config")
ap.add_argument("--compare-body", action="store_true")
ap.add_argument("--body-max-length", type=int, default=256)
args = ap.parse_args()
cfg = load_config(args.config)
proc = resolve(cfg, "processed")

news = pd.read_pickle(proc / "news.pkl")
tone = np.load(proc / f"{_emb_name(cfg)}_tone.npy").astype(np.float32)
news["score"] = tone[news.text_id, 1] - tone[news.text_id, 2]
SCORES = ["score"]
if args.compare_body:
    from marketoracle.config import with_overrides
    bname = _emb_name(with_overrides(cfg, **{"finbert.text": "title_body", "finbert.max_length": args.body_max_length}))
    btone = np.load(proc / f"{bname}_tone.npy").astype(np.float32)
    has = np.load(proc / f"{bname}_has_body.npy")
    news = news[has[news.text_id]].copy()               # same headlines for both scores
    news["score_body"] = btone[news.text_id, 1] - btone[news.text_id, 2]
    SCORES = ["score", "score_body"]
    print(f"comparing on {len(news)} news items with a body\n")
bank = load_bank(cfg, verbose=False)
days = bank.panel.dates

# ---- 1. arrival time -------------------------------------------------------------------------
tod = news.ts.dt.hour * 60 + news.ts.dt.minute
date_only = (news.ts.dt.hour == 23) & (news.ts.dt.minute == 59) & (news.ts.dt.second == 59)
is_td = news.ts.dt.normalize().isin(days)
bucket = np.select(
    [date_only, ~is_td, tod < 9 * 60, tod <= 13 * 60 + 30],
    ["date only (no time)", "non-trading day", "before open (<09:00)", "trading hours (09:00-13:30)"],
    "after close (>13:30)")
news["bucket"] = bucket
print("== arrival time of headlines ==")
print((news.bucket.value_counts(normalize=True) * 100).round(1).to_string(), "\n")

# ---- 2. tone vs returns ------------------------------------------------------------------------
close_dt = days + pd.Timedelta(hours=13, minutes=30)
open_dt = days + pd.Timedelta(hours=9)
# index of the first trading-day close at or after the headline -> "decision day" whose close sees it
t_close = np.searchsorted(close_dt.to_numpy(), news.ts.to_numpy(), side="left")
news["t"] = t_close                                  # headline is known at close of day t
# after-close bucket: published after close of day t-1 ... before open of day t
t_open = np.searchsorted(open_dt.to_numpy(), news.ts.to_numpy(), side="left")
news["after_close"] = (~date_only) & (t_open == t_close) & (news.ts.to_numpy() > close_dt.to_numpy()[
    np.clip(t_close - 1, 0, len(days) - 1)])
news.loc[news.after_close, "kind"] = "after_close"
news.loc[~news.after_close, "kind"] = "before_close"
news.loc[date_only, "kind"] = "date_only"
# for after-close / date-only items the relevant decision day is the previous close (t-1)
news["t_dec"] = np.where(news.kind == "before_close", news.t, news.t - 1)

samples = pd.DataFrame({"t": bank.t_idx, "stock_id": bank.stocks, "next_day": bank.y,
                        "gap": bank.y_ohlc[:, 0], "intraday": bank.y - bank.y_ohlc[:, 0]})
lr = pd.DataFrame(bank.panel.logret, columns=bank.panel.stock_ids).stack().rename("same_day").reset_index()
lr.columns = ["t", "stock_id", "same_day"]
samples = samples.merge(lr, on=["t", "stock_id"], how="left")

rows = []
for col in SCORES:
    for kind in ["before_close", "after_close", "date_only"]:
        s = (news[news.kind == kind].groupby(["t_dec", "stock_id"])[col].agg(["mean", "size"])
             .reset_index().rename(columns={"t_dec": "t"}))
        m = samples.merge(s, on=["t", "stock_id"])
        for ret in ["same_day", "next_day", "gap", "intraday"]:
            g = m.dropna(subset=[ret]).groupby("t")
            ic = g.apply(lambda d: d["mean"].rank().corr(d[ret].rank()) if len(d) >= 5 else np.nan,
                         include_groups=False) if len(m) else pd.Series(dtype=float)
            ic = pd.Series(np.asarray(ic, dtype=float).ravel()).dropna()   # empty groups give a DataFrame
            rows.append({"text": {"score": "headline", "score_body": "headline+body"}[col], "news": kind,
                         "return": ret, "stock-days": len(m), "IC": ic.mean(),
                         "t-stat": ic.mean() / ic.std() * np.sqrt(len(ic)), "days": len(ic)})
out = pd.DataFrame(rows)
print("== FinBERT tone vs returns (daily cross-sectional rank IC) ==")
print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
out.to_csv(resolve(cfg, "results") / ("news_timing_body.csv" if args.compare_body else "news_timing.csv"), index=False)

"""Panel features and the (stock, day) sample bank used for training/evaluation.

A sample (s, t) is everything known at the close of trading day t:

* ``x``        – ``window`` x F matrix of stock/market features for days t-W+1 .. t
* ``news_*``   – up to ``max_news`` headlines about stock s published in the ``news_days`` calendar
                 days before the close of t (newest first), with
                 ``age``  = whole days between publication and the close of t, and
                 ``pos``  = first window position j whose close is after publication (for causal attention)
* ``y``        – target: log return of s from close t to close t+1 (next-day price = close_t * e^y)
* ``y_ohlc``   – next-day candle relative to the reference price ``base_t1`` (= close_t, or the
                 exchange's ex-dividend reference price): log(O/base), log(H/base), log(L/base), y.
                 O/H/L are NaN when the candle is unavailable (masked in the loss).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .news import MARKET_ID, NewsIndex

BASE_FEATURES = ["ret1", "ret5", "ret20", "vol20", "ma5_gap", "ma20_gap", "mkt_ret1", "mkt_ret5", "excess_ret1"]
OHLCV_FEATURES = ["hl_range", "body", "upper_shadow", "lower_shadow", "vol_ratio20"]


@dataclass
class Panel:
    dates: pd.DatetimeIndex          # T trading days
    stock_ids: list[str]             # N stocks
    feats: np.ndarray                # [T, N, F] float32
    feat_names: list[str]
    logret: np.ndarray               # [T, N] adjusted close-to-close log return of day t
    close: np.ndarray                # [T, N] close price
    ohl: np.ndarray                  # [T, N, 3] raw open / high / low (NaN if unavailable)


def build_panel(px: pd.DataFrame, taiex: pd.DataFrame, use_ohlcv: bool | None = None,
                exog_fn=None) -> Panel:
    """exog_fn(dates, stock_ids, volume) -> {name: wide frame}: extra features (see data/exog.py)."""
    dates = pd.DatetimeIndex(sorted(set(taiex["date"]) & set(px["date"])))
    stock_ids = sorted(px["stock_id"].unique())

    def wide(col):
        return px.pivot(index="date", columns="stock_id", values=col).reindex(index=dates, columns=stock_ids)

    r = wide("logret")
    close = wide("close")
    mkt = taiex.set_index("date")["taiex_logret"].reindex(dates)
    logp = r.fillna(0).cumsum()  # adjusted log-price (up to a per-stock constant)

    f = {
        "ret1": r,
        "ret5": r.rolling(5).sum(),
        "ret20": r.rolling(20).sum(),
        "vol20": r.rolling(20).std(),
        "ma5_gap": logp - np.log(np.exp(logp).rolling(5).mean()),
        "ma20_gap": logp - np.log(np.exp(logp).rolling(20).mean()),
        "mkt_ret1": pd.DataFrame(np.repeat(mkt.to_numpy()[:, None], len(stock_ids), 1), index=dates, columns=stock_ids),
        "mkt_ret5": pd.DataFrame(np.repeat(mkt.rolling(5).sum().to_numpy()[:, None], len(stock_ids), 1),
                                 index=dates, columns=stock_ids),
    }
    f["excess_ret1"] = r - f["mkt_ret1"]
    names = list(BASE_FEATURES)

    if use_ohlcv is None:  # use candles when (almost) every row has them
        use_ohlcv = bool(px[["open", "high", "low", "volume"]].notna().all(axis=1).mean() > 0.95)
    if use_ohlcv:  # candlestick shape + volume surprise
        o, h, l, v = wide("open"), wide("high"), wide("low"), wide("volume")
        f["hl_range"] = np.log(h / l)
        f["body"] = np.log(close / o)
        f["upper_shadow"] = np.log(h / np.maximum(o, close))
        f["lower_shadow"] = np.log(np.minimum(o, close) / l)
        f["vol_ratio20"] = np.log((v + 1) / (v.rolling(20, min_periods=10).mean() + 1))
        for n in OHLCV_FEATURES:  # a missing candle is neutral (0), it must not drop the sample
            f[n] = f[n].fillna(0.0).where(r.notna())
        names += OHLCV_FEATURES

    if exog_fn is not None:  # extra daily features; unavailable values are neutral (0)
        for n, v in exog_fn(dates, stock_ids, wide("volume")).items():
            f[n] = v.replace([np.inf, -np.inf], np.nan).fillna(0.0).where(r.notna())
            names.append(n)

    feats = np.stack([f[n].to_numpy(np.float64) for n in names], axis=-1).astype(np.float32)
    feats[~np.isfinite(feats)] = np.nan
    ohl = np.stack([wide(c).to_numpy(np.float64) for c in ["open", "high", "low"]], -1).astype(np.float32)
    return Panel(dates, stock_ids, feats, names, r.to_numpy(np.float32), close.to_numpy(np.float32), ohl)


@dataclass
class SampleBank:
    x: np.ndarray            # [S, W, F]
    y: np.ndarray            # [S]      close-to-close log return t -> t+1
    y_ohlc: np.ndarray       # [S, 4]   log(O,H,L,C of t+1 / base_t1)
    base_t1: np.ndarray      # [S]      reference price of t+1 (known at the close of t)
    t_idx: np.ndarray        # [S] index into panel.dates (the decision day t)
    s_idx: np.ndarray        # [S] index into panel.stock_ids
    news_ids: np.ndarray     # [S, K] text id, -1 = padding
    news_age: np.ndarray     # [S, K] days before close of t
    news_pos: np.ndarray     # [S, K] window position at which the item is public
    close_t: np.ndarray      # [S]
    close_t1: np.ndarray     # [S]
    panel: Panel

    def __len__(self):
        return len(self.y)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.panel.dates[self.t_idx]

    @property
    def stocks(self) -> np.ndarray:
        return np.asarray(self.panel.stock_ids)[self.s_idx]

    def news_count(self) -> np.ndarray:
        return (self.news_ids >= 0).sum(1)


def build_samples(panel: Panel, news_index: NewsIndex, window: int, news_days: int, max_news: int,
                  close_time: str = "13:30", start: str | None = None, include_market: bool = False) -> SampleBank:
    T, N, F = panel.feats.shape
    hh, mm = map(int, close_time.split(":"))
    cutoffs = (panel.dates + pd.Timedelta(hours=hh, minutes=mm)).to_numpy("datetime64[s]").astype(np.int64)
    lookback = news_days * 86400
    t0 = max(window - 1, 0 if start is None else int(np.searchsorted(panel.dates, pd.Timestamp(start))))

    xs, ys, ti, si, nid, nage, npos, c0, c1 = ([] for _ in range(9))
    for t in range(t0, T - 1):
        win = panel.feats[t - window + 1: t + 1]          # [W, N, F]
        ok = np.isfinite(win).all(axis=(0, 2)) & np.isfinite(panel.logret[t + 1])
        for s in np.flatnonzero(ok):
            ids, ts = news_index.window(panel.stock_ids[s], cutoffs[t], lookback, max_news)
            if include_market:
                mids, mts = news_index.window(MARKET_ID, cutoffs[t], lookback, max_news)
                ids, ts = np.concatenate([ids, mids]), np.concatenate([ts, mts])
                keep = np.argsort(-ts, kind="stable")[:max_news]
                ids, ts = ids[keep], ts[keep]
            k = len(ids)
            row_id = np.full(max_news, -1, np.int64)
            row_age = np.zeros(max_news, np.int64)
            row_pos = np.zeros(max_news, np.int64)
            row_id[:k] = ids
            row_age[:k] = np.clip((cutoffs[t] - ts) // 86400, 0, news_days - 1)
            row_pos[:k] = np.searchsorted(cutoffs[t - window + 1: t + 1], ts, side="left")
            xs.append(win[:, s]); ys.append(panel.logret[t + 1, s]); ti.append(t); si.append(s)
            nid.append(row_id); nage.append(row_age); npos.append(row_pos)
            c0.append(panel.close[t, s]); c1.append(panel.close[t + 1, s])

    ti_a, si_a = np.asarray(ti, np.int64), np.asarray(si, np.int64)
    y = np.asarray(ys, np.float32)
    c1_a = np.asarray(c1, np.float32)
    base = c1_a * np.exp(-y)                                       # = close_t unless ex-dividend etc.
    ohl = panel.ohl[ti_a + 1, si_a]                                # [S, 3]
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.log(ohl / base[:, None])
    bad = ~np.isfinite(rel).all(1)
    # inconsistent candle (e.g. stale vendor data) -> mask O/H/L
    bad |= (rel[:, 1] < np.maximum(rel[:, 0], y) - 1e-3) | (rel[:, 2] > np.minimum(rel[:, 0], y) + 1e-3)
    rel[bad] = np.nan
    y_ohlc = np.concatenate([rel, y[:, None]], 1).astype(np.float32)
    return SampleBank(
        x=np.stack(xs).astype(np.float32), y=y, y_ohlc=y_ohlc, base_t1=base.astype(np.float32),
        t_idx=ti_a, s_idx=si_a,
        news_ids=np.stack(nid), news_age=np.stack(nage), news_pos=np.stack(npos),
        close_t=np.asarray(c0, np.float32), close_t1=c1_a, panel=panel,
    )


def to_open_decision(bank: SampleBank, news_index: NewsIndex, window: int, news_days: int, max_news: int,
                     open_time: str = "09:00", close_time: str = "13:30") -> SampleBank:
    """Move the decision from the close of t to the opening auction of t+1 (data.decision=open).

    * news: every headline published up to ``open_time`` of t+1 (after-close and overnight items included);
    * features: the price window still ends at the close of t, plus ``open_gap`` = log(open_t+1 / close_t)
      (known once the opening auction has printed), repeated on every window day;
    * target: the intraday return log(close_t+1 / open_t+1), i.e. buy at the open, sell at the close.
    Samples without a valid opening price are dropped.
    """
    gap = bank.y_ohlc[:, 0]
    keep = np.isfinite(gap)
    idx = np.flatnonzero(keep)
    panel = bank.panel
    oh, om = map(int, open_time.split(":"))
    ch, cm = map(int, close_time.split(":"))
    opens = (panel.dates + pd.Timedelta(hours=oh, minutes=om)).to_numpy("datetime64[s]").astype(np.int64)
    closes = (panel.dates + pd.Timedelta(hours=ch, minutes=cm)).to_numpy("datetime64[s]").astype(np.int64)
    lookback = news_days * 86400
    S = len(idx)
    nid = np.full((S, max_news), -1, np.int64)
    nage = np.zeros((S, max_news), np.int64)
    npos = np.zeros((S, max_news), np.int64)
    for r, i in enumerate(idx):
        t = bank.t_idx[i]
        cut = opens[t + 1]
        ids, ts = news_index.window(panel.stock_ids[bank.s_idx[i]], cut, lookback, max_news)
        k = len(ids)
        nid[r, :k] = ids
        nage[r, :k] = np.clip((cut - ts) // 86400, 0, news_days - 1)
        # window day j sees items public before its close; after-close items are seen by the last day
        npos[r, :k] = np.minimum(np.searchsorted(closes[t - window + 1: t + 1], ts, side="left"), window - 1)
    g = gap[idx]
    x = np.concatenate([bank.x[idx], np.repeat(g[:, None, None], bank.x.shape[1], 1)], -1).astype(np.float32)
    y = (bank.y[idx] - g).astype(np.float32)
    open_px = (bank.base_t1[idx] * np.exp(g)).astype(np.float32)
    y_ohlc = np.full((S, 4), np.nan, np.float32)
    y_ohlc[:, 3] = y
    new_panel = Panel(panel.dates, panel.stock_ids, panel.feats, panel.feat_names + ["open_gap"], panel.logret,
                      panel.close, panel.ohl)
    return SampleBank(x=x, y=y, y_ohlc=y_ohlc, base_t1=open_px, t_idx=bank.t_idx[idx], s_idx=bank.s_idx[idx],
                      news_ids=nid, news_age=nage, news_pos=npos, close_t=open_px, close_t1=bank.close_t1[idx],
                      panel=new_panel)


def tone_features(bank: SampleBank, score: np.ndarray) -> np.ndarray:
    """[S, W, 2] per window day: mean FinBERT tone (P(pos) - P(neg)) of the stock's headlines that became
    public on that day (0 if none) and log(1 + number of headlines). Uses the same news slots the
    cross attention sees (``news_ids`` / ``news_pos``), so nothing beyond the decision time."""
    S, K = bank.news_ids.shape
    W = bank.x.shape[1]
    m = bank.news_ids >= 0
    sc = np.where(m, score[np.clip(bank.news_ids, 0, None)], 0.0)
    flat = (np.arange(S)[:, None] * W + bank.news_pos).ravel()
    tot = np.bincount(flat, sc.ravel(), S * W).reshape(S, W)
    cnt = np.bincount(flat, m.ravel().astype(float), S * W).reshape(S, W)
    return np.stack([tot / np.maximum(cnt, 1), np.log1p(cnt)], -1).astype(np.float32)


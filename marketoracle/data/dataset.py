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
                exog_fn=None, peer_cat: pd.Series | None = None) -> Panel:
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

    if peer_cat is not None:  # r33: mean return of the other same-category stocks on day t (category 其他 / alone -> 0)
        cat = peer_cat.reindex(stock_ids)
        r5 = f["ret5"]
        p1 = pd.DataFrame(0.0, index=dates, columns=stock_ids)
        p5 = pd.DataFrame(0.0, index=dates, columns=stock_ids)
        for s in stock_ids:
            q = [p for p in stock_ids if p != s and cat[p] == cat[s] and cat[s] != "其他"]
            if q:
                p1[s] = r[q].mean(axis=1, skipna=True)
                p5[s] = r5[q].mean(axis=1, skipna=True)
        f["peer_ret1"] = p1.fillna(0.0).where(r.notna())
        f["peer_ret5"] = p5.fillna(0.0).where(r.notna())
        names += ["peer_ret1", "peer_ret5"]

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
    news_src: np.ndarray | None = None   # r27: [S, K] source of each headline (SOURCE_CODES), 0 = own / padding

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


# r27: source code of a headline row (0 = the stock's own headlines)
SOURCE_CODES = {"own": 0, "macro": 1, "sector": 2, "rel": 3, "peer": 4, "corr": 4}   # r32: corr peers count as peers


def source_code(src: str) -> int:
    kind = src.split(":")[1]           # X:macro, X:sector:<cat>, X:rel:<sid>, X:peer:<cat>, X:corr:<sid>
    return SOURCE_CODES[kind]


def news_cutoffs(dates: pd.DatetimeIndex, close_time: str = "13:30", mode: str = "close",
                 open_time: str = "09:00") -> np.ndarray:
    """News cutoff (unix s) of every panel day j: the latest publication time usable by the token of day j.
    mode "close"     (r00): close_time on day j.
    mode "next_open" (r06): open_time on the NEXT trading day j+1 (decision before the open of j+1, so the
                     after-close, overnight and weekend news of j is usable). The last day has no next
                     trading day; it gets open_time of the next calendar day (never a decision day)."""
    if mode == "close":
        hh, mm = map(int, close_time.split(":"))
        cut = dates + pd.Timedelta(hours=hh, minutes=mm)
    elif mode == "next_open":
        hh, mm = map(int, open_time.split(":"))
        nxt = pd.DatetimeIndex(list(dates[1:]) + [dates[-1] + pd.Timedelta(days=1)])
        cut = nxt + pd.Timedelta(hours=hh, minutes=mm)
    else:
        raise ValueError(f"unknown news cutoff mode {mode!r}")
    return cut.to_numpy("datetime64[s]").astype(np.int64)


def build_samples(panel: Panel, news_index: NewsIndex, window: int, news_days: int, max_news: int,
                  close_time: str = "13:30", start: str | None = None, include_market: bool = False,
                  cutoff_mode: str = "close", open_time: str = "09:00", extra: list | None = None,
                  own_ids: list | None = None, extra_cutoff: str | None = None,
                  extra_window: str | None = None) -> SampleBank:
    # r21+: extra[s] = [(source_id, cap), ...] LLM-paired headline sources of stock s (macro / sector); a source
    # headline the stock already has among its own headlines (own_ids[s]) is skipped. Row width = max_news + caps.
    T, N, F = panel.feats.shape
    cutoffs = news_cutoffs(panel.dates, close_time, cutoff_mode, open_time)
    # r35: extra (peer) headlines may use an earlier cutoff ("close" = close_time of day t)
    xcut = cutoffs if extra_cutoff is None else news_cutoffs(panel.dates, close_time, extra_cutoff, open_time)
    lookback = news_days * 86400
    K = max_news + (max((sum(c for _, c in e) for e in extra), default=0) if extra is not None else 0)
    t0 = max(window - 1, 0 if start is None else int(np.searchsorted(panel.dates, pd.Timestamp(start))))

    xs, ys, ti, si, nid, nage, npos, c0, c1, nsrc = ([] for _ in range(10))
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
            if extra is not None:
                xi, xt, xc = [ids], [ts], [np.zeros(len(ids), np.int64)]
                for src, cap in extra[s]:
                    # same window start as the own headlines (cutoff - lookback); only the end moves to xcut
                    xlb = lookback - int(cutoffs[t] - xcut[t])
                    if extra_window == "after_close":   # r36: only (close of t, cutoff]
                        # capped at the 7-day window (long holidays put up to 12.8 days between close and next open)
                        xlb = min(lookback, int(xcut[t] - news_cutoffs(panel.dates[t:t + 1], close_time, "close", open_time)[0]))
                    eids, ets = news_index.window(src, xcut[t], xlb, 10 ** 9)
                    m = ~np.isin(eids, own_ids[s]) & ~np.isin(eids, np.concatenate(xi))
                    xi.append(eids[m][:cap]); xt.append(ets[m][:cap])
                    xc.append(np.full(len(xi[-1]), source_code(src), np.int64))
                ids, ts, codes = np.concatenate(xi), np.concatenate(xt), np.concatenate(xc)
            else:
                codes = np.zeros(len(ids), np.int64)
            k = len(ids)
            row_id = np.full(K, -1, np.int64)
            row_age = np.zeros(K, np.int64)
            row_pos = np.zeros(K, np.int64)
            row_src = np.zeros(K, np.int64)
            row_src[:len(codes)] = codes
            row_id[:k] = ids
            row_age[:k] = np.clip((cutoffs[t] - ts) // 86400, 0, news_days - 1)
            row_pos[:k] = np.searchsorted(cutoffs[t - window + 1: t + 1], ts, side="left")
            xs.append(win[:, s]); ys.append(panel.logret[t + 1, s]); ti.append(t); si.append(s)
            nid.append(row_id); nage.append(row_age); npos.append(row_pos); nsrc.append(row_src.astype(np.int8))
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
        close_t=np.asarray(c0, np.float32), close_t1=c1_a, panel=panel, news_src=np.stack(nsrc),
    )


def fold_split(bank: SampleBank, fold: dict, val_months: int) -> dict[str, np.ndarray]:
    dates = bank.dates
    test_start, test_end = pd.Timestamp(fold["test_start"]), pd.Timestamp(fold["test_end"])
    val_start = test_start - pd.DateOffset(months=val_months)
    test = np.flatnonzero((dates >= test_start) & (dates <= test_end))
    val = np.flatnonzero((dates >= val_start) & (dates < test_start))
    # Purge the last training day: its target (t+1 return) falls inside the validation period.
    train_days = dates[dates < val_start].unique().sort_values()
    train = np.flatnonzero(dates < train_days[-1]) if len(train_days) else np.empty(0, int)
    # Validation targets must not reach into the test period either.
    val_days = dates[val].unique().sort_values()
    if len(val_days):
        val = val[dates[val] < val_days[-1]]
    return {"train": train, "val": val, "test": test}

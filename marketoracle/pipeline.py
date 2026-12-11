"""Data preparation (raw -> processed artifacts) and cached loading of the sample bank."""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT, resolve
from .data.exog import build_exog
from .data.dataset import SampleBank, build_panel, build_samples
from .data.news import NewsIndex, is_forum, load_news
from .data.prices import load_prices, load_universe


def _rp(path) -> Path:
    """Config file path; relative paths are taken from the repo root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def pre2023_corr(panel) -> pd.DataFrame:
    """Daily log-return correlation 2019-01..2022-12 (before any news / training data), stock x stock."""
    pre = panel.dates < pd.Timestamp("2023-01-01")
    return pd.DataFrame(panel.logret[pre], columns=panel.stock_ids).corr(min_periods=200)


def extra_sources(cfg: dict, news: pd.DataFrame, stock_ids, panel=None) -> tuple[pd.DataFrame, list]:
    """r21+: headlines the LLM (pairing/classify.py, Llama-3-Taiwan-8B) put at level macro go to every stock
    (source X:macro, at most data.extra_news.macro per sample); level sector goes to the stocks of that TWSE
    category (source X:sector:<cat>, at most .sector; stocks of category 其他 get none). A headline's time is its
    earliest (timestamp-rule-applied) time in news.pkl. Returns (rows [stock_id, ts, text_id], per-stock sources)."""
    e = cfg["data"]["extra_news"]
    if e.get("macro") or e.get("sector"):
        directory = _rp(e["classify"])
        files = sorted(directory.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"Missing headline classifications in {directory}. Run pairing/cls_taiwan.sh.")
        cls = pd.concat(pd.read_csv(f, usecols=["text_id", "level", "sector"]) for f in files)
    first = news.groupby("text_id")["ts"].min()
    rows, srcs = [], [[] for _ in stock_ids]
    if e.get("macro"):
        tid = cls.loc[cls["level"] == "macro", "text_id"].to_numpy()
        rows.append(pd.DataFrame({"stock_id": "X:macro", "text_id": tid, "ts": first.reindex(tid).to_numpy()}))
        for l in srcs:
            l.append(("X:macro", int(e["macro"])))
    if e.get("sector"):
        c = cls[cls["level"] == "sector"]
        if e.get("sector_verified"):   # r22v: keep only titles the second LLM pass calls industry-wide (A)
            v = pd.read_csv(_rp(e["sector_verified"]))
            c = c[c["text_id"].isin(v.loc[v["verify"] == "A", "text_id"])]
        rows.append(pd.DataFrame({"stock_id": "X:sector:" + c["sector"].astype(str).to_numpy(),
                                  "text_id": c["text_id"].to_numpy(),
                                  "ts": first.reindex(c["text_id"]).to_numpy()}))
        cat = load_universe(resolve(cfg, "raw")).set_index("stock_id")["industry_category"]
        if e.get("sector_shuffle") is not None:   # control: derangement of the categories (no stock keeps its own)
            cats = sorted(set(cat) - {"其他"})
            rng = np.random.default_rng(int(e["sector_shuffle"]))
            while True:
                perm = rng.permutation(len(cats))
                if (perm != np.arange(len(cats))).all():
                    break
            m = {c: cats[p] for c, p in zip(cats, perm)}
            cat = cat.map(lambda c: m.get(c, c))
        for l, s in zip(srcs, stock_ids):
            if cat[s] != "其他":
                l.append((f"X:sector:{cat[s]}", int(e["sector"])))
    if e.get("related"):   # r23: retrieved (not ticker-tagged) headlines the LLM labelled related / target
        directory = _rp(e["label"])
        files = sorted(directory.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"Missing related-headline labels in {directory}. See pairing/DESIGN.md.")
        lab = pd.concat(pd.read_csv(f, usecols=["stock_id", "text_id", "field", "label"], dtype={"stock_id": str})
                        for f in files)
        lab = lab[(lab["field"] != "tagged") & lab["label"].isin(["related", "target"])]
        lab = lab.drop_duplicates(["stock_id", "text_id"])
        rows.append(pd.DataFrame({"stock_id": "X:rel:" + lab["stock_id"].to_numpy(), "text_id": lab["text_id"].to_numpy(),
                                  "ts": first.reindex(lab["text_id"]).to_numpy()}))
        for l, s in zip(srcs, stock_ids):
            l.append((f"X:rel:{s}", int(e["related"])))
    if e.get("peers"):   # r25: same-TWSE-category stocks' own (ticker-tagged) headlines, no LLM
        cat = load_universe(resolve(cfg, "raw")).set_index("stock_id")["industry_category"]
        own = news[news["stock_id"].isin(cat.index)]
        own = own.assign(cat=own["stock_id"].map(cat))
        own = own[own["cat"] != "其他"].drop_duplicates(["cat", "text_id"])
        rows.append(pd.DataFrame({"stock_id": "X:peer:" + own["cat"].to_numpy(), "text_id": own["text_id"].to_numpy(),
                                  "ts": first.reindex(own["text_id"]).to_numpy()}))
        pc = cat
        if e.get("peers_shuffle") is not None:   # c25 control: derangement of the categories
            cats = sorted(set(cat) - {"其他"})
            rng = np.random.default_rng(int(e["peers_shuffle"]))
            while True:
                perm = rng.permutation(len(cats))
                if (perm != np.arange(len(cats))).all():
                    break
            m = {c: cats[p] for c, p in zip(cats, perm)}
            pc = cat.map(lambda c: m.get(c, c))
        for l, s in zip(srcs, stock_ids):
            if cat[s] != "其他":
                l.append((f"X:peer:{pc[s]}", int(e["peers"])))
    if e.get("corr_peers"):   # r32: own headlines of the k stocks most correlated (2019-2022) with s, any category;
        # only stocks that have same-category peers in r26 (category != 其他 and not alone) get them
        assert panel is not None, "corr_peers needs the panel"
        k = int(e.get("corr_k", 5))
        C = pre2023_corr(panel)
        cat = load_universe(resolve(cfg, "raw")).set_index("stock_id")["industry_category"].reindex(list(stock_ids))
        own = news[news["stock_id"].isin(set(stock_ids))]
        for l, s in zip(srcs, stock_ids):
            if cat[s] == "其他" or (cat == cat[s]).sum() < 2:
                continue
            top = C.loc[s].drop(s).sort_values(ascending=False).index[:k]
            t = own[own["stock_id"].isin(top)].drop_duplicates("text_id")
            rows.append(pd.DataFrame({"stock_id": f"X:corr:{s}", "text_id": t["text_id"].to_numpy(),
                                      "ts": first.reindex(t["text_id"]).to_numpy()}))
            l.append((f"X:corr:{s}", int(e["corr_peers"])))
    x = pd.concat(rows).dropna(subset=["ts"]).sort_values(["stock_id", "ts"], kind="stable").reset_index(drop=True)
    return x, srcs


BANK_VERSION = 2  # bump when the SampleBank format changes (v2: next-day OHLC targets)


def _emb_name(cfg) -> str:
    fb = cfg["finbert"]
    return f"news_emb_{fb['model'].replace('/', '__')}_{fb['pooling']}_{fb['max_length']}"


def prepare(cfg: dict, encode: bool = True) -> None:
    raw, processed = resolve(cfg, "raw"), resolve(cfg, "processed")
    processed.mkdir(parents=True, exist_ok=True)

    px, taiex = load_prices(cfg, raw, processed)
    px.to_csv(processed / f"prices_{cfg['data']['price_source']}.csv", index=False)
    taiex.to_csv(processed / "taiex.csv", index=False)
    print(f"prices: {px['stock_id'].nunique()} stocks, {px['date'].min().date()} .. {px['date'].max().date()}, "
          f"{len(px)} rows")

    ids = load_universe(raw)["stock_id"].tolist()
    news = load_news(raw, ids, include_market=True)
    texts = pd.Index(news["title"].unique())
    news["text_id"] = texts.get_indexer(news["title"])
    news.to_pickle(processed / "news.pkl")
    print(f"news: {len(news)} items, {len(texts)} unique headlines, {news['ts'].min()} .. {news['ts'].max()}")

    if encode:
        from .data.embed import encode_texts
        fb = cfg["finbert"]
        emb, tone = encode_texts(list(texts), fb["model"], fb["max_length"], fb["batch_size"], fb["pooling"])
        np.save(processed / f"{_emb_name(cfg)}.npy", emb)
        np.save(processed / f"{_emb_name(cfg)}_tone.npy", tone)
        print(f"embeddings: {emb.shape} -> {processed / _emb_name(cfg)}.npy")


def load_news_features(cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    processed = resolve(cfg, "processed")
    emb = np.load(processed / f"{_emb_name(cfg)}.npy", mmap_mode="r")
    tone = np.load(processed / f"{_emb_name(cfg)}_tone.npy")
    return emb, tone


def _bank_key(cfg: dict) -> str:
    d = cfg["data"]
    kd = {k: v for k, v in d.items() if d.get("exog") or k not in ("exog", "exog_lag")}  # old caches stay valid
    return hashlib.md5(json.dumps({**kd, "_bank_version": BANK_VERSION}, sort_keys=True).encode()).hexdigest()[:10]


def load_bank(cfg: dict, verbose: bool = True) -> SampleBank:
    processed = resolve(cfg, "processed")
    d = cfg["data"]
    key = _bank_key(cfg)
    cache = processed / f"bank_{key}.pkl"
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)

    px = pd.read_csv(processed / f"prices_{d['price_source']}.csv", dtype={"stock_id": str}, parse_dates=["date"])
    taiex = pd.read_csv(processed / "taiex.csv", parse_dates=["date"])
    news = pd.read_pickle(processed / "news.pkl")
    if d.get("news_filter") == "no_forum":       # r05: drop CMoney forum posts / blog columns, keep text_id
        news = news[~is_forum(news)]
    elif d.get("news_filter"):
        raise ValueError(f"unknown data.news_filter {d['news_filter']!r}")
    if d.get("news_cutoff", "close") == "next_open":
        news = shift_hour_rounded(news)
    exog_fn = None
    if d.get("exog"):
        def exog_fn(dates, stock_ids, volume):
            return build_exog(resolve(cfg, "raw"), processed, dates, stock_ids, volume, list(d["exog"]),
                              d.get("exog_lag", 1))
    peer_cat = None
    if d.get("peer_price"):   # r33: same-category peers' mean return as price features
        peer_cat = load_universe(resolve(cfg, "raw")).set_index("stock_id")["industry_category"]
    panel = build_panel(px, taiex, exog_fn=exog_fn, peer_cat=peer_cat)
    extra = own = None
    if d.get("extra_news"):
        x, extra = extra_sources(cfg, news, panel.stock_ids, panel=panel)
        own = [np.unique(news.loc[news["stock_id"] == s, "text_id"].to_numpy()) for s in panel.stock_ids]
        news = pd.concat([news[["stock_id", "ts", "text_id"]], x], ignore_index=True)
    index = NewsIndex(news, news["text_id"].to_numpy())
    bank = build_samples(panel, index, d["window"], d["news_days"], d["max_news"], d["close_time"],
                         start=cfg["evaluation"]["first_data_day"], include_market=d["include_market_news"],
                         cutoff_mode=d.get("news_cutoff", "close"), open_time=d.get("open_time", "09:00"),
                         extra=extra, own_ids=own, extra_cutoff=d.get("extra_cutoff"),
                         extra_window=d.get("extra_window"))
    with open(cache, "wb") as fh:
        pickle.dump(bank, fh, protocol=5)
    if verbose:
        cnt = bank.news_count()
        print(f"samples: {len(bank)} ({bank.dates.min().date()} .. {bank.dates.max().date()}), features "
              f"{panel.feat_names}; news per sample mean {cnt.mean():.1f}, zero-news {np.mean(cnt == 0):.1%}")
    return bank


def news_peer_weight(cfg: dict, bank: SampleBank, verbose: bool = True) -> np.ndarray:
    """r30: weight [S, K] float32 of every bank headline; 1 except peer headlines (news_src == 4). A peer headline
    of stock s gets corr(s, p) / mean_q corr(s, q): p = the same-category stock the headline is tagged to (max corr
    if several), q = all same-category stocks of s; corr = daily log-return correlation 2019-01..2022-12, before any
    news or training data. So the mean weight over a stock's peers is 1 and the peer share is unchanged on average."""
    from .data.dataset import SOURCE_CODES
    assert bank.news_src is not None, "news_peer_weight needs a bank with news_src (data.news_source)"
    power = float(cfg["model"].get("peer_corr_power", 1.0))   # r31: corr^power / mean corr^power
    cache = resolve(cfg, "processed") / (f"peer_w_{_bank_key(cfg)}.npy" if power == 1.0 else f"peer_w_{_bank_key(cfg)}_p{power:g}.npy")
    if cache.exists():
        w = np.load(cache)
        assert w.shape == bank.news_ids.shape, (w.shape, bank.news_ids.shape)
        return w
    P = bank.panel
    C = pre2023_corr(P).clip(lower=0.01) ** power
    cat = load_universe(resolve(cfg, "raw")).set_index("stock_id")["industry_category"].reindex(P.stock_ids)
    sid = np.asarray(P.stock_ids)
    rel = {}
    for s in sid:
        q = [p for p in sid if p != s and cat[p] == cat[s] and cat[s] != "其他"]
        if q:
            m = C.loc[s, q].mean()
            rel[s] = {p: C.loc[s, p] / m for p in q}
    news = pd.read_pickle(resolve(cfg, "processed") / "news.pkl")
    tags = news[news["stock_id"].isin(set(sid))].groupby("text_id")["stock_id"].agg(list)
    w = np.ones(bank.news_ids.shape, np.float32)
    rr, cc = np.nonzero(bank.news_src == SOURCE_CODES["peer"])
    for r, c in zip(rr, cc):
        s = sid[bank.s_idx[r]]
        ws = [rel[s][p] for p in tags.get(bank.news_ids[r, c], []) if p in rel[s]]
        assert ws, (s, bank.news_ids[r, c])
        w[r, c] = max(ws)
    if verbose:
        v = w[bank.news_src == SOURCE_CODES["peer"]]
        print(f"peer weights: n {len(v)}, mean {v.mean():.3f}, quantiles 5/50/95 % "
              f"{np.percentile(v, 5):.3f} / {np.median(v):.3f} / {np.percentile(v, 95):.3f}")
    tmp = cache.with_suffix(".tmp.npy")
    np.save(tmp, w)
    tmp.rename(cache)
    return w


def news_age_days(cfg: dict, bank: SampleBank) -> np.ndarray:
    """r09: exact real-valued age (cutoff_t - ts) / 86400 in days of every bank headline, float32 [S, K]
    (padding = 0). The bank only stores the clipped integer age floor(...), so the publish time ts is looked up
    again by (stock, text_id) -- unique per stock after load_news de-duplication -- in news.pkl with the same
    timestamp rule as the bank (shift_hour_rounded under next_open), and cutoff_t = news_cutoffs(...)[t_idx].
    Checked against the bank: floor(age) clipped to [0, news_days-1] == bank.news_age for every headline.
    Cached next to the bank as age_days_<bank key>.npy."""
    from .data.dataset import news_cutoffs
    processed = resolve(cfg, "processed")
    d = cfg["data"]
    cache = processed / f"age_days_{_bank_key(cfg)}.npy"
    if cache.exists():
        age = np.load(cache)
        assert age.shape == bank.news_ids.shape, (age.shape, bank.news_ids.shape)
        return age
    if d["include_market_news"]:
        raise NotImplementedError("news_age_days: market headlines are not supported")
    news = pd.read_pickle(processed / "news.pkl")
    if d.get("news_cutoff", "close") == "next_open":
        news = shift_hour_rounded(news)
    sidx = {s: i for i, s in enumerate(bank.panel.stock_ids)}
    M = int(news["text_id"].max()) + 1
    xts = None
    if d.get("extra_news"):   # r21+: extra headlines are not (stock, text_id) rows; their ts = earliest ts
        x, _ = extra_sources(cfg, news, bank.panel.stock_ids, panel=bank.panel)
        xts = x.drop_duplicates("text_id").set_index("text_id")["ts"].to_numpy(dtype="datetime64[s]").astype(np.int64)
        xidx = pd.Index(x.drop_duplicates("text_id")["text_id"])
    news = news[news["stock_id"].isin(sidx)]
    code = news["stock_id"].map(sidx).to_numpy(np.int64) * M + news["text_id"].to_numpy(np.int64)
    ts = news["ts"].to_numpy(dtype="datetime64[s]").astype(np.int64)
    lut = pd.Index(code)
    assert lut.is_unique, "(stock, text_id) not unique in news.pkl"

    valid = bank.news_ids >= 0
    q = (bank.s_idx[:, None] * M + bank.news_ids)[valid]
    pos = lut.get_indexer(q)
    tsq = ts[np.maximum(pos, 0)]
    if xts is not None:
        miss = pos < 0
        xp = xidx.get_indexer(bank.news_ids[valid][miss])
        assert (xp >= 0).all(), "extra headline not found"
        tsq[miss] = xts[xp]
    else:
        assert (pos >= 0).all(), "bank headline not found in news.pkl"
    cut = news_cutoffs(bank.panel.dates, d["close_time"], d.get("news_cutoff", "close"),
                       d.get("open_time", "09:00"))[bank.t_idx]                                  # [S]
    age = np.zeros(bank.news_ids.shape, np.float64)
    age[valid] = (np.broadcast_to(cut[:, None], valid.shape)[valid] - tsq) / 86400.0
    nd = d["news_days"]
    assert (age[valid] >= 0).all() and (age[valid] < nd).all(), "age outside [0, news_days)"
    assert np.array_equal(np.clip(np.floor(age[valid]), 0, nd - 1).astype(np.int64), bank.news_age[valid]), \
        "floor(age_days) != bank.news_age"
    age = age.astype(np.float32)
    tmp = cache.with_suffix(".tmp.npy")
    np.save(tmp, age)
    tmp.rename(cache)
    return age


def shift_hour_rounded(news: pd.DataFrame) -> pd.DataFrame:
    """r06: a timestamp on an exact hour (mm:ss = 00:00 Taipei; 17 % of stock headlines, mostly 15:00 / 16:00)
    or r00's date-only marker 23:59:59 is treated as a date-level stamp of Taipei date D whose real time may
    lie in the next day: it becomes usable only at 23:59:59 of D+1 (so first at the next open after D+1).
    text_id is unchanged; rows are re-sorted by (stock_id, ts) for NewsIndex."""
    t = news["ts"]
    rounded = ((t.dt.minute == 0) & (t.dt.second == 0)) | ((t.dt.hour == 23) & (t.dt.minute == 59) & (t.dt.second == 59))
    news = news.assign(ts_raw=t, ts=t.where(~rounded, t.dt.normalize() + pd.Timedelta(days=1, hours=23, minutes=59, seconds=59)))
    return news.sort_values(["stock_id", "ts"], kind="stable").reset_index(drop=True)


def news_features_for(cfg: dict) -> np.ndarray | None:
    """The per-headline vectors the model consumes, according to cfg.model.news_input."""
    if not cfg["model"]["use_news"]:
        return None
    emb, tone = load_news_features(cfg)
    kind = cfg["model"].get("news_input", "finbert")
    if kind == "finbert":
        return np.asarray(emb)
    if kind == "sentiment":
        return tone
    raise ValueError(f"unknown news_input {kind!r}")

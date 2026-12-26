"""Data preparation (raw -> processed artifacts) and cached loading of the sample bank."""
from __future__ import annotations

import hashlib
import json
import pickle

import numpy as np
import pandas as pd

from .config import resolve
from .data.exog import build_exog
from .data.dataset import SampleBank, build_panel, build_samples, to_open_decision
from .data.news import NewsIndex, load_news
from .data.prices import load_prices, load_universe


BANK_VERSION = 2  # bump when the SampleBank format changes (v2: next-day OHLC targets)


def _emb_name(cfg) -> str:
    fb = cfg["finbert"]
    body = "_body" if fb.get("text", "title") == "title_body" else ""  # scripts/encode_bodies.py
    return f"news_emb_{fb['model'].replace('/', '__')}_{fb['pooling']}_{fb['max_length']}{body}"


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


def load_bank(cfg: dict, verbose: bool = True) -> SampleBank:
    processed = resolve(cfg, "processed")
    d = cfg["data"]
    kd = {k: v for k, v in d.items() if d.get("exog") or k not in ("exog", "exog_lag")}  # old caches stay valid
    if kd.get("decision", "close") == "close":
        kd.pop("decision", None)
    if str(cfg["evaluation"]["first_data_day"]) != "2023-01-01":  # sample start (default keeps old cache names)
        kd["_first_data_day"] = str(cfg["evaluation"]["first_data_day"])
    key = hashlib.md5(json.dumps({**kd, "_bank_version": BANK_VERSION}, sort_keys=True).encode()).hexdigest()[:10]
    cache = processed / f"bank_{key}.pkl"
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)

    px = pd.read_csv(processed / f"prices_{d['price_source']}.csv", dtype={"stock_id": str}, parse_dates=["date"])
    taiex = pd.read_csv(processed / "taiex.csv", parse_dates=["date"])
    news = pd.read_pickle(processed / "news.pkl")
    exog_fn = None
    if d.get("exog"):
        def exog_fn(dates, stock_ids, volume):
            return build_exog(resolve(cfg, "raw"), processed, dates, stock_ids, volume, list(d["exog"]),
                              d.get("exog_lag", 1))
    panel = build_panel(px, taiex, exog_fn=exog_fn)
    index = NewsIndex(news, news["text_id"].to_numpy())
    bank = build_samples(panel, index, d["window"], d["news_days"], d["max_news"], d["close_time"],
                         start=cfg["evaluation"]["first_data_day"], include_market=d["include_market_news"])
    if d.get("decision", "close") == "open":  # decide at the next open: overnight news + opening gap
        bank = to_open_decision(bank, index, d["window"], d["news_days"], d["max_news"], close_time=d["close_time"])
    with open(cache, "wb") as fh:
        pickle.dump(bank, fh, protocol=5)
    if verbose:
        cnt = bank.news_count()
        print(f"samples: {len(bank)} ({bank.dates.min().date()} .. {bank.dates.max().date()}), features "
              f"{panel.feat_names}; news per sample mean {cnt.mean():.1f}, zero-news {np.mean(cnt == 0):.1%}")
    return bank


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

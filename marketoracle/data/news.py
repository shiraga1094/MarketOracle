"""Stock news headlines (Taiwanese financial news, per stock).

Raw files: ``news/<stock_id>.csv`` with ``date,stock_id,link,source,title``; timestamps are UTC
(the hourly histogram peaks at 01:00 UTC = 09:00 Taipei open). Rows stamped exactly 16:00:00 UTC
(= 00:00 Taipei) are date-only items whose real publication time is unknown; to avoid look-ahead
they are moved to 23:59:59 Taipei of that date, i.e. they only become usable on the next close.

Leakage rule ("to predict tomorrow's price we can only use information available up to today's
market close"): a headline can be used for the sample (stock s, day t) iff
``publish_time <= close_time of day t`` (13:30 Taipei).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

MARKET_ID = "MKT"
_SUFFIXES = re.compile(r"\s*(?:[-|｜]\s*(?:股市爆料同學會|聯合新聞網|[^-|｜]{1,20}(?:新聞|財經|網|雲|日報|股市|MSN|CMoney\S*)))+\s*$")


def clean_title(title: str, source: str) -> str:
    t = str(title).strip()
    if source and t.endswith(source):  # "... - ETtoday財經雲"
        t = t[: -len(source)].rstrip(" -|｜")
    t = _SUFFIXES.sub("", t)
    t = re.sub(r"\s+", " ", t).strip(" -|｜")
    return t


def _read(path: Path, stock_id: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig", usecols=["date", "source", "title"])
    df["stock_id"] = stock_id
    return df


def load_news(raw: Path, stock_ids: list[str], include_market: bool = False) -> pd.DataFrame:
    """Returns [stock_id, ts (Taipei, naive), title] sorted by (stock_id, ts), de-duplicated."""
    frames = [_read(raw / "news" / f"{sid}.csv", sid) for sid in stock_ids if (raw / "news" / f"{sid}.csv").exists()]
    if include_market:
        for f in sorted((raw / "news_market").glob("*.csv")):
            frames.append(_read(f, MARKET_ID))
    df = pd.concat(frames, ignore_index=True).dropna(subset=["date", "title"])

    utc = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df[utc.notna()].copy()
    utc = utc[utc.notna()]
    tpe = utc.dt.tz_convert("Asia/Taipei").dt.tz_localize(None)
    date_only = (utc.dt.hour == 16) & (utc.dt.minute == 0) & (utc.dt.second == 0)
    tpe = tpe.where(~date_only, tpe.dt.normalize() + pd.Timedelta(hours=23, minutes=59, seconds=59))
    df["ts"] = tpe
    df["title"] = [clean_title(t, s if isinstance(s, str) else "") for t, s in zip(df["title"], df["source"])]
    df = df[df["title"].str.len() >= 4]

    # The same headline is syndicated by many outlets: keep its first appearance per stock.
    df = df.sort_values(["stock_id", "ts"]).drop_duplicates(["stock_id", "title"], keep="first")
    return df[["stock_id", "ts", "source", "title"]].reset_index(drop=True)


FORUM_SOURCES = {"CMoney", "理財寶"}                      # 股市爆料同學會 forum is published under these
_FORUM_TITLE = re.compile(r"^\d{4}\s*\S+?\s*-|股市爆料同學會")   # forum post format "2330 台積電 - ..."
_NEWS_BRACKET = re.compile(r"^【[^】]*新聞】")                 # CMoney投資網誌 news flashes, e.g. 【即時新聞】


def is_forum(df: pd.DataFrame) -> np.ndarray:
    """True for non-news CMoney items (round r05): forum posts of 股市爆料同學會 and CMoney投資網誌 columns.
    Kept: CMoney投資網誌 items whose title starts with a 【…新聞】 tag, and CMoney / 理財寶 items that are not
    in the forum post format (e.g. relayed news)."""
    src = df["source"].fillna("")
    title = df["title"].fillna("")
    forum = src.isin(FORUM_SOURCES) & title.str.contains(_FORUM_TITLE)
    blog = (src == "CMoney投資網誌") & ~title.str.contains(_NEWS_BRACKET)
    return (forum | blog).to_numpy()


class NewsIndex:
    """Fast lookup of the K most recent headlines of a stock before a cutoff time."""

    def __init__(self, news: pd.DataFrame, text_ids: np.ndarray):
        self.by_stock: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        news = news.assign(_tid=text_ids)
        for sid, g in news.groupby("stock_id", sort=False):
            ts = g["ts"].to_numpy(dtype="datetime64[s]").astype(np.int64)
            self.by_stock[sid] = (ts, g["_tid"].to_numpy(np.int64))

    def window(self, stock_id: str, cutoff: int, lookback_s: int, k: int) -> tuple[np.ndarray, np.ndarray]:
        """(text_ids, publish_ts) of the latest <=k items with cutoff-lookback < ts <= cutoff, newest first."""
        if stock_id not in self.by_stock:
            return np.empty(0, np.int64), np.empty(0, np.int64)
        ts, tid = self.by_stock[stock_id]
        hi = np.searchsorted(ts, cutoff, side="right")
        lo = np.searchsorted(ts, cutoff - lookback_s, side="right")
        lo = max(lo, hi - k)
        return tid[lo:hi][::-1], ts[lo:hi][::-1]

"""Daily price panel for the TW top-50 stocks + TAIEX.

Two sources:

* ``local``    – shipped dataset. TWSE closes come from ``twse/pe/*.json`` (證交所 個股日本益比 table,
                 which carries 收盤價), the two TPEx stocks (3293, 8069) from FinMind
                 ``TaiwanStockPrice.csv`` (OHLCV). Returns are adjusted for ex-dividend / capital
                 reduction / par-value change with ``corp_actions/price_adjust_events.csv``:
                 on ``effective_date`` the return is ``close / ref_price`` instead of
                 ``close / prev_close`` (see the dataset CHANGELOG).
* ``yfinance`` – OHLCV with ``auto_adjust=True`` (2330.TW, 8069.TWO, ...). Needs network.
                 Note: yfinance has a few hundred bad days for TW stocks (stale prices, shifted dates,
                 moves beyond the +-10% daily limit), so it is not used for returns by default.
* ``hybrid``   – (default) returns/close from ``local`` (official exchange data) and the candlestick
                 shape (open/high/low relative to close) + volume from ``yfinance``.

Output is a long DataFrame ``[date, stock_id, open, high, low, close, volume, logret]`` where
``logret`` is the adjusted close-to-close log return of that day, plus a TAIEX frame.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

TAIEX_NAME = "發行量加權股價指數"


def _num(x) -> float:
    try:
        v = float(str(x).replace(",", ""))
    except ValueError:
        return np.nan
    return v if v > 0 else np.nan  # "0.00" / "--" = no trade that day


def load_universe(raw: Path) -> pd.DataFrame:
    info = pd.read_csv(raw / "top50_info.csv", dtype={"stock_id": str})
    return info[["stock_id", "stock_name", "industry_category", "type"]]


def load_taiex(raw: Path, start: str) -> pd.DataFrame:
    rows = []
    for f in sorted((raw / "twse" / "index").glob("*.json")):
        day = pd.Timestamp(f.stem)
        if day < pd.Timestamp(start):
            continue
        j = json.loads(f.read_text(encoding="utf-8"))
        for t in j.get("tables", []):
            for r in t.get("data") or []:
                if r and r[0] == TAIEX_NAME:
                    rows.append((day, _num(r[1])))
    df = pd.DataFrame(rows, columns=["date", "taiex"]).drop_duplicates("date").sort_values("date")
    df["taiex_logret"] = np.log(df["taiex"]).diff()
    return df.reset_index(drop=True)


def _local_twse_close(raw: Path, ids: set[str], start: str) -> pd.DataFrame:
    rows = []
    for f in sorted((raw / "twse" / "pe").glob("*.json")):
        day = pd.Timestamp(f.stem)
        if day < pd.Timestamp(start):
            continue
        j = json.loads(f.read_text(encoding="utf-8"))
        if j.get("stat") != "OK":
            continue  # holiday / no trading
        fields = j["fields"]
        i_id, i_close = fields.index("證券代號"), fields.index("收盤價")
        for r in j["data"]:
            if r[i_id] in ids:
                rows.append((day, r[i_id], _num(r[i_close])))
    return pd.DataFrame(rows, columns=["date", "stock_id", "close"])


def _local_tpex(raw: Path, ids: set[str], start: str) -> pd.DataFrame:
    df = pd.read_csv(raw / "corp_actions" / "finmind" / "TaiwanStockPrice.csv",
                     dtype={"stock_id": str}, encoding="utf-8-sig", parse_dates=["date"])
    df = df[df["stock_id"].isin(ids) & (df["date"] >= start)]
    df = df.rename(columns={"max": "high", "min": "low", "Trading_Volume": "volume"})
    return df[["date", "stock_id", "open", "high", "low", "close", "volume"]]


def _adjusted_logret(px: pd.DataFrame, events: pd.DataFrame) -> pd.Series:
    """Close-to-close log return, using the exchange reference price on adjustment days."""
    px = px.sort_values(["stock_id", "date"])
    prev = px.groupby("stock_id")["close"].shift(1)
    ev = events[["stock_id", "effective_date", "ref_price"]].rename(columns={"effective_date": "date"})
    ev = ev.groupby(["stock_id", "date"], as_index=False)["ref_price"].last()
    m = px[["stock_id", "date"]].merge(ev, on=["stock_id", "date"], how="left")
    base = np.where(m["ref_price"].notna().to_numpy(), m["ref_price"].to_numpy(), prev.to_numpy())
    return pd.Series(np.log(px["close"].to_numpy() / base), index=px.index)


def load_local_prices(raw: Path, start: str) -> pd.DataFrame:
    uni = load_universe(raw)
    twse = set(uni.loc[uni["type"] == "twse", "stock_id"])
    tpex = set(uni.loc[uni["type"] != "twse", "stock_id"])
    px = pd.concat([_local_twse_close(raw, twse, start), _local_tpex(raw, tpex, start)], ignore_index=True)
    for c in ["open", "high", "low", "volume"]:
        if c not in px:
            px[c] = np.nan
    # TWSE rows have no OHLCV in the local dataset -> keep them NaN, features handle it.
    events = pd.read_csv(raw / "corp_actions" / "price_adjust_events.csv", dtype={"stock_id": str},
                         encoding="utf-8-sig", parse_dates=["effective_date"])
    px = px.sort_values(["stock_id", "date"]).reset_index(drop=True)
    px["logret"] = _adjusted_logret(px, events)
    return px[["date", "stock_id", "open", "high", "low", "close", "volume", "logret"]]


def load_yfinance_prices(raw: Path, start: str, end: str, cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_csv(cache, dtype={"stock_id": str}, parse_dates=["date"])
    import yfinance as yf  # optional dependency

    uni = load_universe(raw)
    frames = []
    for sid, typ in zip(uni["stock_id"], uni["type"]):
        ticker = f"{sid}.TW" if typ == "twse" else f"{sid}.TWO"
        d = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False, multi_level_index=False)
        if d.empty:
            raise RuntimeError(f"yfinance returned nothing for {ticker}")
        d = d.reset_index().rename(columns=str.lower)
        d["stock_id"] = sid
        frames.append(d[["date", "stock_id", "open", "high", "low", "close", "volume"]])
    px = pd.concat(frames, ignore_index=True)
    px["date"] = pd.to_datetime(px["date"]).dt.tz_localize(None).dt.normalize()
    px = px.sort_values(["stock_id", "date"]).reset_index(drop=True)
    px["logret"] = np.log(px["close"]).groupby(px["stock_id"]).diff()
    cache.parent.mkdir(parents=True, exist_ok=True)
    px.to_csv(cache, index=False)
    return px


def load_prices(cfg: dict, raw: Path, processed: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    start, end = cfg["data"]["price_start"], cfg["data"]["price_end"]
    src = cfg["data"]["price_source"]
    if src == "local":
        px = load_local_prices(raw, start)
        px = px[px["date"] < end]
    elif src == "yfinance":
        px = load_yfinance_prices(raw, start, end, processed / "prices_yfinance.csv")
    elif src == "hybrid":
        loc = load_local_prices(raw, start)
        loc = loc[loc["date"] < end]
        yf = load_yfinance_prices(raw, start, end, processed / "prices_yfinance.csv")
        m = loc.merge(yf[["date", "stock_id", "open", "high", "low", "close", "volume"]],
                      on=["date", "stock_id"], how="left", suffixes=("", "_yf"))
        scale = m["close"] / m["close_yf"]
        for c in ["open", "high", "low"]:
            # keep the exchange value when present (TPEx rows), else rescale yfinance's candle to the official close
            v = m[f"{c}_yf"] * scale
            m[c] = m[c].fillna(v)
        m["volume"] = m["volume"].fillna(m["volume_yf"])
        # a candle that is inconsistent with the official close (bad yfinance day) is dropped
        bad = (m["high"] < m["close"] * 0.999) | (m["low"] > m["close"] * 1.001) | (m["high"] / m["low"] > 1.25)
        m.loc[bad, ["open", "high", "low"]] = np.nan
        px = m[["date", "stock_id", "open", "high", "low", "close", "volume", "logret"]]
    else:
        raise ValueError(f"unknown price_source {src!r}")
    taiex = load_taiex(raw, start)
    return px, taiex[taiex["date"] < end].reset_index(drop=True)

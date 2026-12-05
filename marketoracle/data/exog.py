"""Extra (exogenous) daily features beyond price and news, grouped so each group can be switched on.

Stock level (TWSE daily reports; FinMind files for the two TPEx stocks):
  margin   – margin-purchase / short-sale balances:  margin_chg, short_chg, short_margin_ratio, margin_level
  sbl      – securities-lending short sales:          sbl_chg, sbl_level
  daytrade – day-trading share of volume:             daytrade_ratio
Market level (same value for every stock):
  inst     – net buy of the three institutional investor groups / market turnover:
             inst_foreign, inst_trust, inst_dealer
  futures  – TAIEX futures foreign net open interest (from 2023-11, 0 before) and the TXO put/call OI ratio
  us       – NASDAQ composite log return of the last US session

Timing: TWSE / TAIFEX reports of day d are published in the evening of d, after the 13:30 close at
which the forecast for d+1 is made, so they are shifted by ``lag`` trading days (default 1: day t
sees reports up to t-1). A US session of date d ends at ~05:00 Taipei on d+1, so it is usable from
Taiwan day d+1 on (no further shift).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

GROUPS = {
    "margin": ["margin_chg", "short_chg", "short_margin_ratio", "margin_level"],
    "sbl": ["sbl_chg", "sbl_level"],
    "daytrade": ["daytrade_ratio"],
    "inst": ["inst_foreign", "inst_trust", "inst_dealer"],
    "futures": ["fut_foreign_oi", "pc_oi_ratio"],
    "us": ["nasdaq_ret"],
}
MARKET_GROUPS = {"inst", "futures", "us"}


def _n(v) -> float:
    try:
        return float(str(v).replace(",", "").strip())
    except ValueError:
        return np.nan


def _daily_json(folder: Path):
    for f in sorted(folder.glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        if d.get("stat") == "OK":
            yield pd.Timestamp(f.stem), d


def _table(d: dict, key: str) -> dict | None:
    for t in d.get("tables", []):
        if key in t.get("title", ""):
            return t
    return None


def load_stock_raw(raw: Path, stock_ids: list[str]) -> pd.DataFrame:
    """Long frame date, stock_id, fin_bal, fin_prev, short_bal, short_prev (lots), sbl_bal, sbl_prev, dt_shares."""
    ids = set(stock_ids)
    rows: dict[tuple, dict] = {}

    def put(date, sid, **kv):
        rows.setdefault((date, sid), {}).update(kv)

    for date, d in _daily_json(raw / "twse" / "margin"):
        t = _table(d, "融資融券彙總")
        for r in (t or {}).get("data", []):
            if r[0].strip() in ids:
                put(date, r[0].strip(), fin_prev=_n(r[5]), fin_bal=_n(r[6]), short_prev=_n(r[11]), short_bal=_n(r[12]))
    for date, d in _daily_json(raw / "twse" / "sbl"):
        for r in d.get("data", []):
            if r[0].strip() in ids:
                put(date, r[0].strip(), sbl_prev=_n(r[8]), sbl_bal=_n(r[12]))
    for date, d in _daily_json(raw / "twse" / "daytrade"):
        t = _table(d, "標的")
        for r in (t or {}).get("data", []):
            if len(r) > 3 and r[0].strip() in ids:
                put(date, r[0].strip(), dt_shares=_n(r[3]))

    fin = raw / "fin"
    for sid in ids:  # TPEx stocks (FinMind)
        f = fin / "TaiwanStockMarginPurchaseShortSale" / f"{sid}.csv"
        if f.exists():
            for r in pd.read_csv(f).itertuples():
                put(pd.Timestamp(r.date), sid, fin_prev=r.MarginPurchaseYesterdayBalance,
                    fin_bal=r.MarginPurchaseTodayBalance, short_prev=r.ShortSaleYesterdayBalance,
                    short_bal=r.ShortSaleTodayBalance)
        f = fin / "TaiwanDailyShortSaleBalances" / f"{sid}.csv"
        if f.exists():
            for r in pd.read_csv(f).itertuples():
                put(pd.Timestamp(r.date), sid, sbl_prev=r.SBLShortSalesPreviousDayBalance,
                    sbl_bal=r.SBLShortSalesCurrentDayBalance)
        f = fin / "TaiwanStockDayTrading" / f"{sid}.csv"
        if f.exists():
            for r in pd.read_csv(f).itertuples():
                put(pd.Timestamp(r.date), sid, dt_shares=r.Volume)
    df = pd.DataFrame([{"date": k[0], "stock_id": k[1], **v} for k, v in rows.items()])
    return df.sort_values(["date", "stock_id"]).reset_index(drop=True)


def _taifex_csv(folder: Path) -> pd.DataFrame:
    parts = []
    for f in sorted(folder.glob("*.csv")):
        for enc in ("utf-8-sig", "big5", "cp950"):
            try:
                parts.append(pd.read_csv(f, encoding=enc, index_col=False))
                break
            except (UnicodeDecodeError, pd.errors.ParserError):
                continue
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def load_market_raw(raw: Path) -> pd.DataFrame:
    """Daily market frame indexed by Taiwan report date (before any lag) + 'nasdaq_ret' by usable date."""
    out: dict[pd.Timestamp, dict] = {}
    for date, d in _daily_json(raw / "twse" / "inst_total"):
        v = {r[0]: (_n(r[1]), _n(r[2]), _n(r[3])) for r in d.get("data", [])}
        tot = v.get("合計")
        if not tot:
            continue
        turnover = tot[0] + tot[1]
        dealer = sum(v[k][2] for k in v if k.startswith("自營商"))
        foreign = next((v[k][2] for k in v if k.startswith("外資及陸資")), np.nan)
        out[date] = {"inst_foreign": foreign / turnover, "inst_trust": v.get("投信", (0, 0, np.nan))[2] / turnover,
                     "inst_dealer": dealer / turnover}
    mkt = pd.DataFrame.from_dict(out, orient="index")

    fi = _taifex_csv(raw / "taifex" / "fut_inst")
    if not fi.empty:
        fi = fi[(fi["商品名稱"].str.strip() == "臺股期貨") & (fi["身份別"].str.strip() == "外資及陸資")]
        s = pd.Series(pd.to_numeric(fi["多空未平倉口數淨額"], errors="coerce").to_numpy() / 1e5,
                      index=pd.to_datetime(fi["日期"].str.strip()))
        mkt = mkt.join(s.rename("fut_foreign_oi").groupby(level=0).last(), how="outer")
    pc = _taifex_csv(raw / "taifex" / "pc_ratio")
    if not pc.empty:
        s = pd.Series(pd.to_numeric(pc["買賣權未平倉量比率%"], errors="coerce").to_numpy() / 100,
                      index=pd.to_datetime(pc["日期"].astype(str).str.strip()))
        mkt = mkt.join(s.rename("pc_oi_ratio").groupby(level=0).last(), how="outer")
    return mkt.sort_index()


def load_us(raw: Path) -> pd.Series:
    """NASDAQ log return indexed by the first Taipei calendar day on which it is known (US date + 1)."""
    f = raw / "fred" / "NASDAQCOM.csv"
    s = pd.read_csv(f, parse_dates=["observation_date"]).set_index("observation_date").iloc[:, 0]
    s = pd.to_numeric(s, errors="coerce").dropna()
    r = np.log(s).diff().dropna()
    r.index = r.index + pd.Timedelta(days=1)
    return r


def build_exog(raw: Path, processed: Path, dates: pd.DatetimeIndex, stock_ids: list[str], volume: pd.DataFrame,
               groups: list[str], lag: int = 1) -> dict[str, pd.DataFrame]:
    """Wide [dates x stocks] frames for the requested groups (NaN = unavailable, filled with 0 later)."""
    unknown = set(groups) - set(GROUPS)
    if unknown:
        raise ValueError(f"unknown exog groups {sorted(unknown)}; choose from {list(GROUPS)}")
    out: dict[str, pd.DataFrame] = {}
    stock_groups = [g for g in groups if g not in MARKET_GROUPS]
    if stock_groups:
        cache = processed / "exog_stock.csv"
        if cache.exists():
            st = pd.read_csv(cache, dtype={"stock_id": str}, parse_dates=["date"])
        else:
            st = load_stock_raw(raw, stock_ids)
            st.to_csv(cache, index=False)

        def wide(col):
            return st.pivot(index="date", columns="stock_id", values=col).reindex(index=dates, columns=stock_ids)

        vol20 = volume.rolling(20, min_periods=5).mean()
        f = {}
        if "margin" in groups:
            fb, fp, sb, sp = wide("fin_bal"), wide("fin_prev"), wide("short_bal"), wide("short_prev")
            f["margin_chg"] = np.log((fb + 1) / (fp + 1))
            f["short_chg"] = np.log((sb + 1) / (sp + 1))
            f["short_margin_ratio"] = sb / (fb + 1)
            f["margin_level"] = np.log1p(fb * 1000 / (vol20 + 1))
        if "sbl" in groups:
            b, p = wide("sbl_bal"), wide("sbl_prev")
            f["sbl_chg"] = np.log((b + 1) / (p + 1))
            f["sbl_level"] = np.log1p(b / (vol20 + 1))
        if "daytrade" in groups:
            f["daytrade_ratio"] = (wide("dt_shares") / (volume + 1)).clip(0, 1)
        for k, v in f.items():
            out[k] = v.shift(lag)
    mk = [g for g in groups if g in {"inst", "futures"}]
    if mk:
        cache = processed / "exog_market.csv"
        if cache.exists():
            m = pd.read_csv(cache, index_col=0, parse_dates=True)
        else:
            m = load_market_raw(raw)
            m.to_csv(cache)
        m = m.reindex(dates)
        for g in mk:
            for c in GROUPS[g]:
                out[c] = pd.DataFrame(np.repeat(m[c].shift(lag).to_numpy()[:, None], len(stock_ids), 1),
                                      index=dates, columns=stock_ids)
    if "us" in groups:
        r = load_us(raw)
        # sum of all US sessions that became known after the previous Taiwan day, up to day t
        cum = r.cumsum()
        at = cum.reindex(cum.index.union(dates)).ffill().reindex(dates)
        val = at.diff()
        out["nasdaq_ret"] = pd.DataFrame(np.repeat(val.to_numpy()[:, None], len(stock_ids), 1),
                                         index=dates, columns=stock_ids)
    return out

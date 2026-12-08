"""Rebuild the price files that are missing from our copy of the dataset, from public no-key sources.

The baseline code (marketoracle/data/prices.py, price_source=hybrid) reads
  corp_actions/finmind/TaiwanStockPrice.csv   OHLCV of the 2 TPEx stocks (FinMind format)
  corp_actions/price_adjust_events.csv        stock_id, effective_date, ref_price
  <processed>/prices_yfinance.csv             yfinance OHLCV cache (candles + volume)
The teammate had the first two inside datasets_2026-11-06.7z; we do not. This script rebuilds them:

* TPEx OHLCV   <- TPEx 個股日成交資訊 (www.tpex.org.tw/www/zh-tw/afterTrading/tradingStock), one call
                  per stock-month; volume 張 x 1000 = shares (FinMind Trading_Volume is shares).
* events       <- exchange reference prices
                  TWSE TWT49U 除權除息計算結果表 (資料日期, 除權息參考價)
                  TWSE TWTAUU 減資恢復買賣參考價格 (恢復買賣日期, 恢復買賣參考價)
                  TWSE TWTB8U 變更面額恢復買賣參考價格 (恢復買賣日期, 恢復買賣參考價)
                  TPEx exDailyQ 除權除息 (除權息日期, 除權息參考價)
                  TPEx revivt 減資恢復買賣 (恢復買賣日期, 減資恢復買賣開始日參考價格)
                  The published (scheduled) dates are kept in events_exchange_dates.csv; in
                  price_adjust_events.csv `effective_date` is moved to the stock's next trading day when
                  the market was closed on the ex-date (typhoon days), `ex_date` keeps the published one.
* yfinance     <- marketoracle.data.prices.load_yfinance_prices (the repo's own function, same call).

Run where Yahoo is not rate-limited (yfinance gave HTTP 429 on our lab server), then copy the outputs.

    python scripts/fetch_public_data.py --raw <.../Dataset/external> --out <dir> [--skip-yf]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from marketoracle.data.prices import _local_twse_close, load_universe, load_yfinance_prices  # noqa: E402

START, END = "2019-01-01", "2026-11-07"  # same range as configs/tuned.yaml (END exclusive)
UA = {"User-Agent": "Mozilla/5.0"}


def get_json(url: str, pause: float = 2.5) -> dict:
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                out = json.loads(r.read().decode("utf-8"))
            time.sleep(pause)  # TWSE/TPEx block clients that send more than a few requests per 5 s
            return out
        except Exception as e:  # noqa: BLE001
            print(f"  retry {attempt + 1}: {e}", flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(url)


def roc(s: str) -> pd.Timestamp:
    """ROC date: '108年01月02日' | '108/01/02' | '1080102' -> Timestamp."""
    s = str(s).strip().replace("年", "/").replace("月", "/").replace("日", "")
    if "/" not in s:
        s = f"{s[:-4]}/{s[-4:-2]}/{s[-2:]}"
    y, m, d = s.split("/")
    return pd.Timestamp(int(y) + 1911, int(m), int(d))


def num(x) -> float:
    try:
        return float(str(x).replace(",", ""))
    except ValueError:
        return np.nan


def tpex_prices(ids: list[str]) -> pd.DataFrame:
    rows = []
    months = pd.period_range(START, pd.Timestamp(END) - pd.Timedelta(days=1), freq="M")
    for sid in ids:
        for m in months:
            j = get_json(f"https://www.tpex.org.tw/www/zh-tw/afterTrading/tradingStock?code={sid}"
                         f"&date={m.year}/{m.month:02d}/01&response=json", pause=1.5)
            tab = j["tables"][0]
            f = tab["fields"]  # 日 期, 成交張數, 成交仟元, 開盤, 最高, 最低, 收盤, 漲跌, 筆數
            for r in tab.get("data") or []:
                rows.append({"date": roc(r[0]), "stock_id": sid,
                             "Trading_Volume": num(r[1]) * 1000, "Trading_money": num(r[2]) * 1000,
                             "open": num(r[3]), "max": num(r[4]), "min": num(r[5]), "close": num(r[6]),
                             "spread": num(r[7]), "Trading_turnover": num(r[8])})
            assert f[0].replace(" ", "") == "日期" and f[6] == "收盤", f
        print(f"TPEx {sid}: {sum(r['stock_id'] == sid for r in rows)} days", flush=True)
    df = pd.DataFrame(rows)
    df = df[(df["date"] >= START) & (df["date"] < END)].sort_values(["stock_id", "date"])
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return df.reset_index(drop=True)


def events(twse_ids: set[str], tpex_ids: set[str]) -> pd.DataFrame:
    ev = []
    s, e = pd.Timestamp(START), pd.Timestamp(END) - pd.Timedelta(days=1)
    years = range(s.year, e.year + 1)
    for y in years:  # TWSE ex-rights / ex-dividend
        a, b = max(s, pd.Timestamp(y, 1, 1)), min(e, pd.Timestamp(y, 12, 31))
        j = get_json(f"https://www.twse.com.tw/rwd/zh/exRight/TWT49U?startDate={a:%Y%m%d}&endDate={b:%Y%m%d}"
                     "&response=json")
        f = j["fields"]
        for r in j.get("data") or []:
            if r[f.index("股票代號")] in twse_ids:
                ev.append((r[f.index("股票代號")], roc(r[f.index("資料日期")]), num(r[f.index("除權息參考價")]),
                           num(r[f.index("除權息前收盤價")]), f"twse_exright_{r[f.index('權/息')]}"))
    for path, kind in [("reducation/TWTAUU", "twse_capital_reduction"), ("change/TWTB8U", "twse_par_value")]:
        j = get_json(f"https://www.twse.com.tw/rwd/zh/{path}?startDate={s:%Y%m%d}&endDate={e:%Y%m%d}&response=json")
        f = j["fields"]
        for r in j.get("data") or []:
            sid = r[f.index("股票代號")].strip()
            if sid in twse_ids:
                ev.append((sid, roc(r[f.index("恢復買賣日期")]), num(r[f.index("恢復買賣參考價")]),
                           num(r[f.index("停止買賣前收盤價格")]), kind))
    for y in years:  # TPEx ex-rights / ex-dividend
        a, b = max(s, pd.Timestamp(y, 1, 1)), min(e, pd.Timestamp(y, 12, 31))
        j = get_json(f"https://www.tpex.org.tw/www/zh-tw/bulletin/exDailyQ?startDate={a:%Y/%m/%d}"
                     f"&endDate={b:%Y/%m/%d}&response=json")
        t = j["tables"][0]
        f = t["fields"]
        assert len(t["data"]) == t.get("totalCount", len(t["data"])), "TPEx exDailyQ is paginated"
        for r in t["data"]:
            sid = r[f.index("代號")].strip()
            if sid in tpex_ids:
                ev.append((sid, roc(r[f.index("除權息日期")]), num(r[f.index("除權息參考價")]),
                           num(r[f.index("除權息前收盤價")]), f"tpex_exright_{r[f.index('權/息')].strip()}"))
    j = get_json(f"https://www.tpex.org.tw/www/zh-tw/bulletin/revivt?startDate={s:%Y/%m/%d}&endDate={e:%Y/%m/%d}"
                 "&response=json")
    t = j["tables"][0]
    f = t["fields"]
    for r in t["data"]:
        sid = r[f.index("股票代號")].strip()
        if sid in tpex_ids:
            ev.append((sid, roc(r[f.index("恢復買賣日期")]), num(r[f.index("減資恢復買賣開始日參考價格")]),
                       num(r[f.index("最後交易日之收盤價格")]), "tpex_capital_reduction"))
    df = pd.DataFrame(ev, columns=["stock_id", "effective_date", "ref_price", "prev_close", "kind"])
    df = df.sort_values(["effective_date", "stock_id"]).reset_index(drop=True)
    df["effective_date"] = df["effective_date"].dt.strftime("%Y-%m-%d")
    return df


def align_to_trading_days(ev: pd.DataFrame, raw: Path, tp: pd.DataFrame, twse: set[str]) -> pd.DataFrame:
    """The exchanges list the scheduled ex-date. When the market was closed that day (typhoon days, e.g.
    2024-07-24/25 and 2026-07-10), the adjustment applies on the next trading day of that stock, which is
    the day prices.py must use (it matches events to price rows by date)."""
    px = pd.concat([_local_twse_close(raw, twse, START), tp[["date", "stock_id"]].assign(date=lambda d: pd.to_datetime(d["date"]))])
    days = {s: np.sort(g["date"].to_numpy()) for s, g in px.groupby("stock_id")}
    ev = ev.rename(columns={"effective_date": "ex_date"})
    ex = pd.to_datetime(ev["ex_date"])
    def first_day_on_or_after(s, d):
        i = np.searchsorted(days[s], np.datetime64(d))
        return days[s][i] if i < len(days[s]) else np.datetime64(d)  # after the last price day: unused

    eff = [first_day_on_or_after(s, d) for s, d in zip(ev["stock_id"], ex)]
    ev.insert(1, "effective_date", pd.to_datetime(eff).strftime("%Y-%m-%d"))
    moved = ev[ev["effective_date"] != ev["ex_date"]]
    print(f"events moved to the next trading day: {len(moved)}\n{moved.to_string()}", flush=True)
    return ev


ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True, help=".../Dataset/external (needs top50_info.csv and twse/pe)")
ap.add_argument("--out", required=True)
ap.add_argument("--skip-yf", action="store_true")
ap.add_argument("--reuse", action="store_true", help="reuse downloaded events_exchange_dates.csv / TPEx prices")
args = ap.parse_args()
raw, out = Path(args.raw), Path(args.out)
(out / "corp_actions" / "finmind").mkdir(parents=True, exist_ok=True)
uni = load_universe(raw)
twse = set(uni.loc[uni["type"] == "twse", "stock_id"])
tpex = sorted(uni.loc[uni["type"] != "twse", "stock_id"])

f_ev = out / "corp_actions" / "events_exchange_dates.csv"   # as published (scheduled ex-dates)
f_tp = out / "corp_actions" / "finmind" / "TaiwanStockPrice.csv"
if not (args.reuse and f_ev.exists()):
    events(twse, set(tpex)).to_csv(f_ev, index=False, encoding="utf-8-sig")
ev = pd.read_csv(f_ev, dtype={"stock_id": str}, encoding="utf-8-sig")
print(f"events: {len(ev)}\n{ev['kind'].value_counts().to_string()}", flush=True)
if not (args.reuse and f_tp.exists()):
    tpex_prices(tpex).to_csv(f_tp, index=False, encoding="utf-8-sig")
tp = pd.read_csv(f_tp, dtype={"stock_id": str}, encoding="utf-8-sig")
ev = align_to_trading_days(ev, raw, tp, twse)
ev.to_csv(out / "corp_actions" / "price_adjust_events.csv", index=False, encoding="utf-8-sig")
if not args.skip_yf:
    yf = load_yfinance_prices(raw, START, END, out / "prices_yfinance.csv")
    print(f"yfinance: {yf['stock_id'].nunique()} stocks, {len(yf)} rows")

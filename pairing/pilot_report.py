from pathlib import Path
"""CPU only. Summarise the pilots: label distribution + examples (out/pilot_examples.md) and how often max_news=50
would bind for r10 / r21..r24 on the fully classified month (out/cap_check.csv).

  python pilot_report.py --sample-tag pilot1000 --month-tag m202610 --month 2026-10 --stocks 2330,2317,2603
"""
import argparse

import numpy as np
import pandas as pd

from common import NEWS_PKL, OUT, twse_sectors

STOCK_SECTOR, _ = twse_sectors()

LOOKBACK = 7 * 86400
MAX_NEWS = 50


def read_cls(tag):
    return pd.concat([pd.read_csv(f, dtype={"tags": str}, parse_dates=["ts"])
                      for f in sorted((OUT / "classify" / tag).glob("chunk_*.csv"))], ignore_index=True)


def shift(ts):
    """Same rule as r06+ pipeline.shift_hour_rounded."""
    r = ((ts.dt.minute == 0) & (ts.dt.second == 0)) | ((ts.dt.hour == 23) & (ts.dt.minute == 59) & (ts.dt.second == 59))
    return ts.where(~r, ts.dt.normalize() + pd.Timedelta(days=1, hours=23, minutes=59, seconds=59))


def unix(ts):
    return ts.to_numpy("datetime64[s]").astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-tag", default="pilot1000")
    ap.add_argument("--month-tag", default="m202610")
    ap.add_argument("--month", default="2026-10")
    ap.add_argument("--stocks", default="2330,2317,2603")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    md = []

    # ---- Sec 3.2 pilot
    c = read_cls(a.sample_tag)
    c["is_mkt"] = c["tags"].str.contains("MKT")
    old = OUT / "classify" / (a.sample_tag + "_v1")
    if old.exists():
        o = read_cls(a.sample_tag + "_v1")[["text_id", "level"]].rename(columns={"level": "level_v1"})
        cmp = c.merge(o, on="text_id")
        print("level changed vs v1:", int((cmp["level"] != cmp["level_v1"]).sum()), "of", len(cmp))
        print(pd.crosstab(cmp["level_v1"], cmp["level"]).to_string())
    print("v2 levels:", c["level"].value_counts().to_dict())
    print("v2 sectors:", c.loc[c["level"] == "sector", "sector"].value_counts().to_dict())
    md += [f"# Pilot examples (Qwen2.5-7B-Instruct-AWQ, greedy, constrained choice, few-shot prompt v2, TWSE sectors)", "",
           f"## Sec 3.2 classification: {len(c)} random unique titles (seed 0)", "",
           "level counts: " + str(c["level"].value_counts().to_dict()), "",
           "sector counts: " + str(c.loc[c["level"] == "sector", "sector"].value_counts().to_dict()), "",
           "MKT-file titles by level: " + str(c.loc[c["is_mkt"], "level"].value_counts().to_dict()), ""]
    for lv in ["macro", "sector", "company"]:
        s = c[c["level"] == lv]
        s = s.sample(min(15, len(s)), random_state=0)
        md += [f"### {lv} (15 random)", "", "| text_id | tags | sector | title |", "|---|---|---|---|"]
        md += [f"| {r.text_id} | {r.tags} | {r.sector if isinstance(r.sector, str) else ''} | {r.title} |"
               for r in s.itertuples()] + [""]

    # ---- Sec 3.3 pilot
    m = read_cls(a.month_tag)
    md += [f"## Sec 3.3 pilot: month {a.month} ({len(m)} titles classified: "
           f"{m['level'].value_counts().to_dict()})", ""]
    stocks = a.stocks.split(",")
    labs = {}
    for s in stocks:
        f = OUT / "label" / a.month_tag / f"{s}.csv"
        if not f.exists():
            continue
        L = pd.read_csv(f, dtype={"stock_id": str, "tags": str}, parse_dates=["ts"])
        labs[s] = L
        L["src"] = np.where(L["field"] == "tagged", "tagged", "retrieved")
        md += [f"### {s}: candidates {len(L)}", "", pd.crosstab(L["src"], L["label"], margins=True).to_markdown(), ""]
        for lab in ["target", "related", "irrelevant"]:
            for src in ["tagged", "retrieved"]:
                x = L[(L["label"] == lab) & (L["src"] == src)]
                x = x.sample(min(5, len(x)), random_state=0)
                if len(x):
                    md += [f"{s} {lab} / {src} (5 random):", ""] + [f"- [{r.level}] {r.title}  (field {r.field})"
                                                                    for r in x.itertuples()] + [""]
    (OUT / "pilot_examples.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # ---- max_news cap check on the classified month
    news = pd.read_pickle(NEWS_PKL)
    news["t"] = unix(shift(news["ts"]))
    m["t"] = unix(shift(m["ts"]))
    px = pd.read_csv(Path(__file__).resolve().parents[1] / "data/processed/prices_hybrid.csv", usecols=["date"], parse_dates=["date"])
    days = pd.DatetimeIndex(sorted(px["date"].unique()))
    cut = unix(pd.Series(days[1:] + pd.Timedelta(hours=9)))          # cutoff of day t = next trading day 09:00
    lo, hi = unix(pd.Series(pd.to_datetime([a.month + "-01"])))[0], unix(pd.Series(pd.to_datetime([a.month + "-01"]) + pd.offsets.MonthBegin(1)))[0]
    ok = (cut - LOOKBACK >= lo) & (cut <= hi)
    cut = cut[ok]
    macro = m.loc[m["level"] == "macro", "t"].to_numpy()
    rows = []
    for s, sec in STOCK_SECTOR.items():
        own = news.loc[news["stock_id"] == s, ["text_id", "t"]]
        sect = m.loc[(m["level"] == "sector") & (m["sector"] == sec), ["text_id", "t"]]
        mac = m.loc[m["level"] == "macro", ["text_id", "t"]]
        sets = {"r10": [own], "r21": [own, mac], "r22": [own, mac, sect]}
        if s in labs:
            L = labs[s].assign(t=unix(shift(labs[s]["ts"])))
            rel = L.loc[L["label"] == "related", ["text_id", "t"]]
            tgt = L.loc[L["label"] == "target", ["text_id", "t"]]
            sets["r23"] = [own, mac, sect, rel]
            sets["r24"] = [tgt, mac, sect, rel]
        for name, parts in sets.items():
            u = pd.concat(parts).sort_values("t").drop_duplicates("text_id")["t"].to_numpy()
            for ct in cut:
                k = int(((u > ct - LOOKBACK) & (u <= ct)).sum())
                rows.append((s, name, ct, k))
    cc = pd.DataFrame(rows, columns=["stock_id", "round", "cutoff", "n"])
    cc.to_csv(OUT / "cap_check.csv", index=False)
    summ = cc.groupby("round")["n"].agg(mean="mean", median="median", p90=lambda x: x.quantile(.9),
                                       frac_over_50=lambda x: (x > MAX_NEWS).mean())
    summ3 = cc[cc["stock_id"].isin(stocks)].groupby(["round"])["n"].agg(
        mean="mean", frac_over_50=lambda x: (x > MAX_NEWS).mean())
    print("macro titles/month", len(macro))
    print("all 50 stocks:\n", summ.round(3).to_string())
    print("pilot stocks:\n", summ3.round(3).to_string())
    print("by sector (r22, frac>50):\n", cc[cc["round"] == "r22"].assign(sec=lambda d: d["stock_id"].map(STOCK_SECTOR))
          .groupby("sec")["n"].agg(mean="mean", frac=lambda x: (x > MAX_NEWS).mean()).round(2).to_string())


if __name__ == "__main__":
    main()

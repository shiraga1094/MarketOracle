"""Sec 3.2: classify every article title as macro / sector / company level; sector-level gets one GICS sector
(second LLM call). Resumable: one CSV per chunk under out/classify/<tag>/.

  python classify.py --tag pilot1000 --sample 1000 --seed 0
  python classify.py --tag m202610 --month 2026-10
  python classify.py --tag all
"""
import argparse
import time

import pandas as pd

from common import OUT, chat, choice_params, load_pool, make_llm, twse_sectors

SYS_LEVEL = """You are a financial news analyst for the Taiwan stock market. Classify the news headline (Traditional Chinese) by the scope of its economic impact:
- macro: national or global economy, central bank / Fed / interest rates, fiscal policy, tariffs, trade, exchange rates, international relations, the overall stock market or index (台股/大盤 up or down), broad-market ETFs such as 0050.
- sector: affects a whole industry or many companies in one sector (an industry's prices, demand or supply, e.g. 記憶體報價, 運價, 整個 AI 伺服器供應鏈, 所有銀行).
- company: about one or a few specific companies (earnings, revenue, orders, products, investment, management, one stock's price move), even if the company's industry is mentioned.
Examples:
聯準會宣布降息一碼 美元走弱 → macro
新台幣貶破32元 央行進場調節 → macro
川普宣布對等關稅 全球股市重挫 → macro
台股收盤大跌350點 失守22000點 → macro
0050受益人數再創新高 ETF資金湧入 → macro
DRAM合約價第四季估再漲15% 記憶體族群走強 → sector
貨櫃運價指數連三週下跌 航運股承壓 → sector
壽險業上半年獲利大增 金控股齊揚 → sector
鴻海加碼投資墨西哥 擴建伺服器產能 → company
陽明8月營收月增12% → company
台積電法說會上修全年營收展望 → company
Answer with exactly one word: macro, sector, or company."""


def sys_sector(cats):
    return ("You are a financial news analyst for the Taiwan stock market. The news headline (Traditional Chinese) "
            "affects a whole industry. Choose the ONE Taiwan Stock Exchange industry category it is most relevant "
            "to (其他 if none fits):\n" + "\n".join(f"- {s}" for s in cats) + "\nAnswer with the category name only.")


def run(llm, titles):
    tok = llm.get_tokenizer()
    out = llm.generate([chat(tok, SYS_LEVEL, f"Headline: {t}") for t in titles],
                       choice_params(["macro", "sector", "company"]), use_tqdm=False)
    level = [o.outputs[0].text.strip() for o in out]
    sector = [""] * len(titles)
    idx = [i for i, l in enumerate(level) if l == "sector"]
    if idx:
        _, cats = twse_sectors()
        out = llm.generate([chat(tok, sys_sector(cats), f"Headline: {titles[i]}") for i in idx],
                           choice_params(cats, max_tokens=12), use_tqdm=False)
        for i, o in zip(idx, out):
            sector[i] = o.outputs[0].text.strip()
    return level, sector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sample", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--month")
    ap.add_argument("--chunk", type=int, default=2000)
    a = ap.parse_args()

    pool = load_pool()
    if a.sample:
        pool = pool.sample(a.sample, random_state=a.seed)
    elif a.month:
        pool = pool[pool["ts"].dt.strftime("%Y-%m") == a.month]
    pool = pool.sort_values("text_id").reset_index(drop=True)
    d = OUT / "classify" / a.tag
    d.mkdir(parents=True, exist_ok=True)
    chunks = [pool.iloc[i:i + a.chunk] for i in range(0, len(pool), a.chunk)]
    todo = [(k, c) for k, c in enumerate(chunks) if not (d / f"chunk_{k:05d}.csv").exists()]
    print(f"{len(pool)} titles, {len(chunks)} chunks, {len(todo)} to do", flush=True)
    if not todo:
        return
    llm = make_llm()
    for k, c in todo:
        t0 = time.time()
        level, sector = run(llm, c["title"].tolist())
        dt = time.time() - t0
        c.assign(level=level, sector=sector).to_csv(d / f"chunk_{k:05d}.csv", index=False)
        with open(d / "timing.log", "a") as fh:
            fh.write(f"chunk {k} n {len(c)} sec {dt:.1f} rate {len(c) / dt:.1f}/s\n")
        print(f"chunk {k}: {len(c)} titles in {dt:.1f}s ({len(c) / dt:.1f}/s)", flush=True)


if __name__ == "__main__":
    main()

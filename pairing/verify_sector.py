"""Second LLM pass on titles classify.py put at level sector: is the headline really about a whole industry /
several companies of one industry (A), mainly one company or group (B), or the whole market / ETF / multi-industry
stock lists (C)? Only A stays sector.

  python verify_sector.py eval            # score on out/sector_check120.csv (my labels) and out/gold300.csv
  python verify_sector.py run <tag>       # all sector titles of out/classify/<tag> -> out/classify_verified/<tag>.csv
"""
import sys
import time

import pandas as pd

from common import OUT, chat, choice_params, make_llm

SYS = """你是台灣股市的新聞分析師。下面這則新聞標題已被認為和某個產業有關。請判斷它主要在講什麼：
A：整個產業，或同一產業的好幾家公司（產業景氣、報價、運價、需求、供應鏈、族群整體走勢）。
B：主要在講一家公司或一個集團（營收、獲利、訂單、投資、人事、股價、權證），就算標題提到產業也算 B。
C：整體股市、指數、ETF、法人買賣超或漲停股清單、跨好幾個產業的個股清單、總體經濟。
範例：
DRAM合約價第四季估再漲15% 記憶體族群走強 → A
貨櫃運價連三週下跌 航運三雄股價承壓 → A
壽險業上半年獲利大增 金控股齊揚 → A
電子代工廠第三季營收一次看 → A
中鋼公布下季盤價 持平 → B
陽明8月營收月增12% → B
華碩權證成交熱絡 → B
鴻海加碼投資墨西哥 擴建伺服器產能 → B
台股收盤大跌350點 電子股領跌 → C
0050成分股調整 新增3檔 → C
《台北股市》外資買超股：台積電、富邦金、長榮 → C
只回答一個字母：A、B 或 C。"""


def verify(llm, titles):
    tok = llm.get_tokenizer()
    out = llm.generate([chat(tok, SYS, f"標題：{t}") for t in titles], choice_params(["A", "B", "C"]), use_tqdm=False)
    return [o.outputs[0].text.strip() for o in out]


def main():
    llm = make_llm()
    if sys.argv[1] == "eval":
        s = pd.read_csv(OUT / "sector_check120.csv")
        s["v"] = verify(llm, s.title.tolist())
        keep = s.v == "A"
        tp = (keep & s.is_sector).sum()
        print(f"check120: kept {keep.sum()}/120; precision {tp}/{keep.sum()} = {tp / max(keep.sum(), 1):.2f} "
              f"(before {s.is_sector.mean():.2f}); recall {tp}/{s.is_sector.sum()} = {tp / s.is_sector.sum():.2f}")
        print(s.groupby(s.ts.str[:4]).apply(lambda g: f"kept {int((g.v == 'A').sum())}, "
                                                      f"right {int(((g.v == 'A') & g.is_sector).sum())}"))
        s.to_csv(OUT / "sector_check120_verified.csv", index=False)
        g = pd.read_csv(OUT / "gold300_pred_llama3_taiwan_8b.csv").fillna("")
        g = g[g.p_level == "sector"].copy()
        g["v"] = verify(llm, g.title.tolist())
        keep = g.v == "A"
        tp = (keep & (g.level == "sector")).sum()
        print(f"gold300 (titles predicted sector: {len(g)}, of which gold sector {int((g.level == 'sector').sum())}): "
              f"kept {keep.sum()}, precision {tp}/{keep.sum()}, recall within predicted {tp}/{int((g.level == 'sector').sum())}")
    else:
        tag = sys.argv[2]
        c = pd.concat(pd.read_csv(f) for f in sorted((OUT / "classify" / tag).glob("*.csv")))
        s = c[c.level == "sector"].copy()
        t0 = time.time()
        s["verify"] = verify(llm, s.title.astype(str).tolist())
        print(f"{len(s)} sector titles in {time.time() - t0:.0f}s: {s.verify.value_counts().to_dict()}")
        (OUT / "classify_verified").mkdir(exist_ok=True)
        s[["text_id", "verify"]].to_csv(OUT / "classify_verified" / f"{tag}.csv", index=False)


if __name__ == "__main__":
    main()

"""Company context (replaces the paper's SEC filings), built from DATA: the LLM reads up to 300 of the stock's own
ticker-tagged titles from 2023 (training period only) and extracts the products/business, customers, suppliers
and competitors that appear in those titles. Not from the LLM's own knowledge.
Output out/profiles.json + out/profiles.md (still LLM output -> human review). Resumable per stock.

  python profiles.py [--redo]
"""
import argparse
import json
import re

import pandas as pd

from common import MODEL, NEWS_PKL, OUT, chat, load_info, make_llm

N_TITLES = 100
LISTS = ["products", "customers", "suppliers", "competitors"]
SYS = """你是台灣股市的產業分析師。下面是某家上市公司 2023 年的新聞標題。只根據這些標題的內容（不要用你自己的知識），
用繁體中文整理出這家公司的資料，只輸出 JSON，格式：
{"industry": "一句話說明主要業務", "products": [...], "customers": [...], "suppliers": [...], "competitors": [...]}
每個清單最多 6 項，只寫公司或產品名稱；標題裡沒有提到的就留空清單。"""


def titles_2023(news, sid, name):
    t = news[(news["stock_id"] == sid) & (news["ts"].dt.year == 2023)]["title"]
    t = t.str.replace(rf"^{sid}\s*{re.escape(name)}\s*-\s*", "", regex=True).str.slice(0, 50)  # forum prefix
    t = t.drop_duplicates()
    if len(t) > N_TITLES:
        t = t.sample(N_TITLES, random_state=0)
    return t.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    from vllm import SamplingParams
    f = OUT / "profiles.json"
    prof = json.loads(f.read_text(encoding="utf-8")) if f.exists() and not a.redo else {}
    info = load_info()
    todo = info[~info["stock_id"].isin(prof)]
    if len(todo):
        news = pd.read_pickle(NEWS_PKL)
        llm = make_llm(max_len=4096)
        tok = llm.get_tokenizer()
        rows, prompts = [], []
        for r in todo.itertuples():
            ts = titles_2023(news, r.stock_id, r.stock_name)
            rows.append((r, len(ts)))
            prompts.append(chat(tok, SYS, f"公司：{r.stock_name}（台股代號 {r.stock_id}）\n2023 年新聞標題：\n"
                                + "\n".join(f"- {t}" for t in ts)))
        from vllm.sampling_params import StructuredOutputsParams
        lst = {"type": "array", "items": {"type": "string", "maxLength": 20}, "maxItems": 6}
        schema = {"type": "object", "required": ["industry"] + LISTS, "additionalProperties": False,
                  "properties": {"industry": {"type": "string", "maxLength": 40}, **{k: lst for k in LISTS}}}
        sp = SamplingParams(temperature=0.0, max_tokens=500, structured_outputs=StructuredOutputsParams(json=schema))
        outs = llm.generate(prompts, sp, use_tqdm=False)
        for (r, n), o in zip(rows, outs):
            txt = o.outputs[0].text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            try:
                p = json.loads(txt)
            except json.JSONDecodeError:
                p = {"raw": txt}
            # keep only list items that literally occur in this stock's 2023 titles (drops the LLM's own knowledge)
            allt = "\n".join(news[(news["stock_id"] == r.stock_id) & (news["ts"].dt.year == 2023)]["title"])
            for k in LISTS:
                if isinstance(p.get(k), list):
                    p["dropped_" + k] = [x for x in p[k] if x not in allt]
                    p[k] = [x for x in p[k] if x in allt]
            p.update(stock_id=r.stock_id, name=r.stock_name, twse_industry=r.industry_category, n_titles_2023=n)
            prof[r.stock_id] = p
        f.write_text(json.dumps(prof, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = ["# Company profiles", "",
             f"Extracted by {MODEL.split(chr(47))[-3]} from up to {N_TITLES} of each stock's own 2023 headlines "
             "(not from the LLM's own knowledge); list items not found verbatim in those titles are dropped.", "",
             "| id | name | TWSE industry | n titles | business | products | customers | suppliers | competitors |",
             "|---|---|---|---|---|---|---|---|---|"]
    for sid, p in sorted(prof.items()):
        j = lambda k: "、".join(map(str, p.get(k) or [])) if isinstance(p.get(k), list) else str(p.get(k, ""))
        lines.append(f"| {sid} | {p['name']} | {p['twse_industry']} | {p['n_titles_2023']} | "
                     f"{p.get('industry', p.get('raw', ''))} | {j('products')} | {j('customers')} | "
                     f"{j('suppliers')} | {j('competitors')} |")
    (OUT / "profiles.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(prof)} profiles, {sum('raw' in p for p in prof.values())} unparsed")


if __name__ == "__main__":
    main()

"""Sec 3.3 step 2: LLM labels each candidate (stock, title) as target / related / irrelevant.
Resumable: one CSV per stock under out/label/<tag>/.

  python label.py --tag m202610 --stocks 2330,2317,2603
"""
import argparse
import time

import pandas as pd

from common import OUT, chat, choice_params, load_profiles, make_llm, profile_text

SYS = """You are a financial news analyst for the Taiwan stock market. Given a target company and a news headline (Traditional Chinese), decide how the headline relates to the target company:
- target: the news is centred on the target company itself.
- related: the news is centred on another company that is linked to the target (a supplier, customer, partner or competitor), so it may affect the target indirectly.
- irrelevant: neither of the above.
Answer with exactly one word: target, related, or irrelevant."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--stocks")
    a = ap.parse_args()
    src = OUT / "candidates" / a.tag
    d = OUT / "label" / a.tag
    d.mkdir(parents=True, exist_ok=True)
    stocks = a.stocks.split(",") if a.stocks else sorted(f.stem for f in src.glob("*.csv") if f.stem.isdigit())
    todo = [s for s in stocks if not (d / f"{s}.csv").exists()]
    if not todo:
        return
    prof = load_profiles()
    llm = make_llm()
    tok = llm.get_tokenizer()
    sp = choice_params(["target", "related", "irrelevant"])
    for s in todo:
        c = pd.read_csv(src / f"{s}.csv", dtype={"stock_id": str, "tags": str})
        ctx = "Target company: " + profile_text(prof[s])
        t0 = time.time()
        out = llm.generate([chat(tok, SYS, f"{ctx}\nHeadline: {t}") for t in c["title"]], sp, use_tqdm=False)
        dt = time.time() - t0
        c["label"] = [o.outputs[0].text.strip() for o in out]
        c.to_csv(d / f"{s}.csv", index=False)
        with open(d / "timing.log", "a") as fh:
            fh.write(f"{s} n {len(c)} sec {dt:.1f} rate {len(c) / dt:.1f}/s\n")
        print(f"{s}: {len(c)} pairs in {dt:.1f}s ({len(c) / dt:.1f}/s) {c['label'].value_counts().to_dict()}", flush=True)


if __name__ == "__main__":
    main()

# FinTexTS-style news pairing for MarketOracle (design + pilot)

Paper: FinTexTS (KDD'26, arXiv 2603.02702), Sec 3.2–3.3. Only the pairing (which headlines go to which stock) is
replicated. The model stays r10 (per-headline FinBERT + cross attention + recency weight, H = 0.25 day,
cutoff 09:00 next trading day, 7-day window). The paper's LLM summarisation / SBERT pooling is NOT used.

## Pipeline

| step | paper | here | script |
|---|---|---|---|
| article pool | news articles | unique titles of `data/processed/news.pkl` (214,076 text_id, incl. 8,472 market-file titles stored as `MKT`); earliest timestamp per title | `common.load_pool` |
| 3.2 level | LLM: macro / sector / company | Qwen2.5-7B-Instruct-AWQ, greedy, output constrained to one of the 3 words | `classify.py` |
| 3.2 sector | 2nd LLM call: one of 11 GICS sectors | same, constrained to the 11 GICS names | `classify.py` |
| 3.3 context | SEC filings | LLM-written profile per stock (see below) | `profiles.py` |
| 3.3 retrieval | embedding retrieval, same date | bge-m3 dense (CLS, L2), query = each profile field (name+industry, products, customers, suppliers, competitors); per Taipei calendar date top-10 company-level titles per field; plus all of the stock's own ticker-tagged titles (any level) | `retrieve.py` |
| 3.3 label | LLM: target / related / irrelevant | same LLM, profile text + headline, constrained output | `label.py` |

All steps resumable (one CSV per chunk / stock under `out/`). Env `pl_llm` (conda-forge python 3.12, vllm 0.34.0,
torch 2.14, transformers 5.22); `pl_marketoracle` untouched. Models from the Hugging Face hub: yentinglin/Llama-3-Taiwan-8B-Instruct (revision 6e78b60dcd134c0b6b14d0cffe682eece83a05d3), pilot Qwen/Qwen2.5-7B-Instruct-AWQ (revision b25037543e9394b818fdfca67ab2a00ecc7dd641).

## Adaptation decisions (and flags)

1. Pool from news.pkl, not from `~/ML_Final/Dataset/external` directly. The raw folder has been updated since the
   frozen copy r10 uses (files differ, market news now runs to 2026-12-06); news.pkl keeps the exact r10 titles,
   text_id and FinBERT embeddings, so no re-encoding and r10 stays the exact baseline. Raw files have only
   `date,stock_id,link,source,title`: title only, no body (confirmed).
2. FLAG: GICS is too coarse for Taiwan: 23 of 50 stocks are Information Technology, so r22 gives every IT stock
   the same huge sector stream (semis, servers, components mixed). Health Care / Utilities / Real Estate news
   pairs with no stock. Alternative: TWSE industry categories (finer, but deviates from the paper).
3. FLAG (major): the LLM-written profiles are often wrong (e.g. 川湖 = touch panels, 台光電 = wafer making,
   台積電 suppliers = 台塑/聯電, 智邦 = cloud storage). Retrieval queries depend on them. They must be corrected
   by a human (or written by a stronger model) before the full run. `out/profiles.md` = LLM-written fact sheet.
4. FLAG: classification quality of the 7B model. Macro is only 1.7% and many single-company headlines are
   called sector (e.g. 「廣達加碼投資越南」 → Consumer Discretionary, 「長榮除息」 → Financials). Most 0050-file
   titles (ETF news) are called company. See `out/pilot_examples.md`.
5. Leakage: classification/labels read only the title; timestamps and cutoff rules stay exactly as r10
   (shift_hour_rounded, 09:00 next trading day). A paired macro/sector/related title uses its earliest
   timestamp over all files (never later than first publication). The LLM's training data may contain later
   events (Qwen2.5 cut-off ~2024, our data 2023-01..2026-11), which can leak through labels/profiles for 2023–24.
6. GPU: `gpu_memory_utilization` was set to 8 GB but the process peaked at ~9.3–10.5 GB (CUDA graphs /
   sampler outside the budget). For the full run use a lower fraction or `enforce_eager`.

## Stock -> GICS sector (from top50_info `industry_category` + what the company does)

| GICS | stocks |
|---|---|
| Energy | 6505 台塑化 |
| Materials | 1301 台塑, 1303 南亞, 2002 中鋼 |
| Industrials | 2603 長榮, 2609 陽明, 2615 萬海 |
| Consumer Discretionary | 2207 和泰車 |
| Consumer Staples | 1216 統一, 2912 統一超 |
| Financials | 5871 中租-KY, 5880 合庫金, 2880–2892 (11 financial holdings) |
| Communication Services | 2412 中華電, 3045 台灣大, 4904 遠傳, 3293 鈊象 (games) |
| Information Technology | 2059 2301 2303 2308 2317 2327 2330 2345 2357 2379 2382 2383 2395 2454 3008 3017 3034 3231 3653 3661 3711 6669 8069 |

## Pilot (2026-12-07)

- 3.2 on 1,000 random titles (seed 0): company 776, sector 207, macro 17. Sector: IT 98, Cons. Disc. 27,
  Industrials 26, Financials 26, Materials 15, Comm. 8, Energy 4, Utilities 2, Health Care 1.
- 3.2 on all 7,267 titles of 2026-10: company 5,749, sector 1,352, macro 166. Throughput 86–92 titles/s.
- 3.3 on 2026-10 (target / related / irrelevant):
  - 2330: 845 tagged + 416 retrieved → 540 / 589 / 132 (retrieved: 5 / 319 / 92)
  - 2317: 279 + 495 → 145 / 421 / 208 (retrieved: 0 / 301 / 194)
  - 2603: 154 + 695 → 95 / 125 / 629 (retrieved: 0 / 75 / 620)
  - labelling 112–121 pairs/s.
- Full-run estimate: classify 214k titles ≈ 41 min; bge-m3 embedding ≈ minutes; labels ≈ 1.4M pairs
  (≈ 94 tagged + ≈ 500 retrieved per stock-month × 50 × 47) ≈ 3.4 h; with model loads ≈ 4.5 h total.

## Proposed rounds (each = previous + one change; mirrors the paper's Fig. 4)

| round | own channel | added |
|---|---|---|
| r21 | r10 (ticker-tagged) | + all macro titles |
| r22 | r10 | + macro + sector titles of the stock's GICS sector |
| r23 | r10 | + macro + sector + related-company titles (label = related) |
| r24 | LLM-labelled target only (tagged or retrieved; irrelevant dropped) | + macro + sector + related |

How extra headlines enter the bank: build a paired table (stock_id, text_id, ts) per round, de-duplicated by
(stock, text_id) with the own-channel row winning, and feed it to the same `NewsIndex` / `build_samples` path as
news.pkl (same 7-day window, cutoff, shift rule, recency weight). All titles already have FinBERT vectors.

max_news = 50 binds (share of (stock, day) samples in 2026-10 with more than 50 headlines in the window):

| | r10 | r21 | r22 | r23* | r24* |
|---|---|---|---|---|---|
| mean headlines / sample | 33 | 69 | 148 | 279 | 275 |
| share > 50 | 19% | 64% | 90% | 100% | 100% |

(* r23/r24 only for 2330, 2317, 2603; r22 IT stocks average 223, 100% over 50.)
With one shared cap of 50 (most recent first), added channels push the stock's own headlines out, so r21 would
change two things (adds macro, drops own news). Proposal: a separate cap per channel — own 50 as r10, plus
macro / sector / related each with its own most-recent-K (e.g. 20 / 30 / 30, fixed before running) — so
each round only adds. Raising a single cap to ~250 is the alternative but costs memory and mixes the change.

"""Shared helpers for the FinTexTS-style news pairing (Sec 3.2 / 3.3).

Article pool = unique titles of the shared news.pkl (the same cleaned titles / text_id the r10 model uses,
including the 0050 market headlines stored as stock_id MKT). Earliest raw timestamp per title is kept.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
NEWS_PKL = Path(__file__).resolve().parents[1] / "data/processed/news.pkl"
INFO_CSV = Path(__file__).resolve().parents[1] / "data/raw/Dataset/external/top50_info.csv"
MODEL = os.environ.get("PAIR_MODEL") or "Qwen/Qwen2.5-7B-Instruct-AWQ"
BGE = "BAAI/bge-m3"

GICS = ["Energy", "Materials", "Industrials", "Consumer Discretionary", "Consumer Staples", "Health Care",
        "Financials", "Information Technology", "Communication Services", "Utilities", "Real Estate"]

# stock -> GICS sector (from top50_info industry_category + what the company does; see DESIGN.md)
STOCK_SECTOR = {
    "6505": "Energy",
    "1301": "Materials", "1303": "Materials", "2002": "Materials",
    "2603": "Industrials", "2609": "Industrials", "2615": "Industrials",
    "2207": "Consumer Discretionary",
    "1216": "Consumer Staples", "2912": "Consumer Staples",
    "5871": "Financials", "5880": "Financials", "2880": "Financials", "2881": "Financials", "2882": "Financials",
    "2883": "Financials", "2884": "Financials", "2885": "Financials", "2886": "Financials", "2887": "Financials",
    "2890": "Financials", "2891": "Financials", "2892": "Financials",
    "2412": "Communication Services", "3045": "Communication Services", "4904": "Communication Services",
    "3293": "Communication Services",
    "8069": "Information Technology", "6669": "Information Technology", "2059": "Information Technology",
    "2395": "Information Technology", "2379": "Information Technology", "2382": "Information Technology",
    "2383": "Information Technology", "2454": "Information Technology", "2301": "Information Technology",
    "2303": "Information Technology", "2308": "Information Technology", "2317": "Information Technology",
    "2327": "Information Technology", "2357": "Information Technology", "2330": "Information Technology",
    "2345": "Information Technology", "3653": "Information Technology", "3661": "Information Technology",
    "3711": "Information Technology", "3008": "Information Technology", "3231": "Information Technology",
    "3034": "Information Technology", "3017": "Information Technology",
}


def load_info() -> pd.DataFrame:
    info = pd.read_csv(INFO_CSV, dtype=str)[["stock_id", "industry_category", "stock_name"]]
    info["gics"] = info["stock_id"].map(STOCK_SECTOR)
    assert info["gics"].notna().all(), info[info["gics"].isna()]
    return info


def twse_sectors() -> tuple[dict, list]:
    """Coordinator decision (departure from the paper): sectors = TWSE industry categories of our stocks + 其他."""
    info = load_info()
    m = dict(zip(info["stock_id"], info["industry_category"]))
    cats = sorted(set(m.values()) - {"其他"}) + ["其他"]
    return m, cats


def load_pool() -> pd.DataFrame:
    """One row per text_id: title, earliest raw Taipei ts, tagged stocks (MKT = market file)."""
    n = pd.read_pickle(NEWS_PKL)
    g = n.groupby("text_id")
    pool = pd.DataFrame({
        "title": g["title"].first(),
        "ts": g["ts"].min(),
        "tags": g["stock_id"].agg(lambda s: ",".join(sorted(set(s)))),
    }).reset_index()
    return pool


def wait_gpu(need_gb: float = 8.0, max_util: int = 20, poll: int = 60):
    """Block until GPU util <= max_util and free memory >= need_gb (other users share the GPU)."""
    while True:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        util, used, total = map(float, q.strip().split("\n")[0].split(","))
        free = (total - used) / 1024
        if util <= max_util and free >= need_gb:
            print(f"[gpu] util {util:.0f}% free {free:.1f} GB -> go", flush=True)
            return total / 1024
        print(f"[gpu] util {util:.0f}% free {free:.1f} GB -> wait", flush=True)
        time.sleep(poll)


def make_llm(mem_gb: float = 6.5, max_len: int = int(os.environ.get("PAIR_MAXLEN", 2048))):
    """Budget 6.5 GB + enforce_eager (no CUDA graphs) so the measured peak stays < 8 GB."""
    from vllm import LLM
    total = wait_gpu(8.0)
    mem_gb = float(os.environ.get("PAIR_MEM_GB", mem_gb))
    q = os.environ.get("PAIR_QUANT") or None   # e.g. bitsandbytes for bf16-only checkpoints
    return LLM(model=MODEL, quantization=q, dtype="float16" if q != "bitsandbytes" else "bfloat16",
               max_model_len=max_len, gpu_memory_utilization=round(mem_gb / total, 3), enable_prefix_caching=True,
               seed=0, enforce_eager=True,
               max_num_batched_tokens=int(os.environ.get("PAIR_BATCH_TOK", 8192)), max_num_seqs=int(os.environ.get("PAIR_MAX_SEQS", 256)))


def choice_params(choices: list[str], max_tokens: int = 8):
    """Greedy decoding constrained to exactly one of `choices` (works with old and new vLLM APIs)."""
    from vllm import SamplingParams
    try:
        from vllm.sampling_params import StructuredOutputsParams
        return SamplingParams(temperature=0.0, max_tokens=max_tokens,
                              structured_outputs=StructuredOutputsParams(choice=choices))
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams
        return SamplingParams(temperature=0.0, max_tokens=max_tokens,
                              guided_decoding=GuidedDecodingParams(choice=choices))


def chat(tok, system: str, user: str) -> str:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    # enable_thinking=False: Qwen3 non-thinking mode; ignored by other chat templates
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def load_profiles() -> dict:
    return json.loads((OUT / "profiles.json").read_text(encoding="utf-8"))


def profile_text(p: dict) -> str:
    def j(k):
        v = p.get(k) or []
        return "、".join(v) if isinstance(v, list) else str(v)
    return (f"{p['name']}（{p['stock_id']}），產業：{p.get('industry', '')}。主要產品：{j('products')}。"
            f"主要客戶：{j('customers')}。主要供應商：{j('suppliers')}。主要競爭者：{j('competitors')}。")

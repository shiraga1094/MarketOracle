"""Cache frozen FinBERT tone and a fixed projection of headline CLS embeddings."""
import argparse
from pathlib import Path

import numpy as np
import torch

from r37_local_ridge import CONFIG
from r40_news_features import tagged_news
from marketoracle.config import load_config, resolve
from marketoracle.data.embed import encode_texts


def encode(titles, output, batch_size):
    if not torch.cuda.is_available():
        raise RuntimeError("This run requires CUDA for timely headline encoding")
    emb, tone = encode_texts(titles.tolist(), "yiyanghkust/finbert-tone-chinese",
                             batch_size=batch_size, device="cuda")
    rng = np.random.default_rng(40)
    projection = rng.normal(0, 1 / np.sqrt(32), size=(emb.shape[1], 32)).astype(np.float32)
    vectors = np.column_stack((tone, emb.astype(np.float32) @ projection))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, titles=titles.to_numpy(dtype=str), vectors=vectors.astype(np.float16))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()
    _, _, titles = tagged_news(resolve(load_config(CONFIG), "raw"))
    print("Unique headlines:", len(titles), flush=True)
    encode(titles, args.out, args.batch)


if __name__ == "__main__":
    main()

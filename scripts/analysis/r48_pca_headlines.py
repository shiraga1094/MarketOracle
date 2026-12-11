"""Freeze a FinBERT PCA representation using only first-fold training headlines."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from r37_local_ridge import CONFIG
from r40_news_features import tagged_news
from marketoracle.config import load_config, resolve
from marketoracle.data.embed import encode_texts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(CONFIG)
    news, _, titles = tagged_news(resolve(cfg, "raw"))
    first_val = pd.Timestamp(cfg["evaluation"]["folds"][0]["test_start"]) - pd.DateOffset(
        months=cfg["evaluation"]["val_months"])
    # Drop Sep 28–29 as a buffer at the first training/validation boundary.
    end = first_val - pd.Timedelta(days=3)
    training_ids = news.loc[news["ts"] < end, "text_id"].unique()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for timely headline encoding")
    embeddings, tone = encode_texts(titles.tolist(), "yiyanghkust/finbert-tone-chinese",
                                   batch_size=256, device="cuda")
    pca = PCA(n_components=96, svd_solver="randomized", random_state=48)
    pca.fit(embeddings[training_ids].astype(np.float32))
    vectors = pca.transform(embeddings.astype(np.float32))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, titles=titles.to_numpy(dtype=str), tone=tone,
                        vectors=vectors.astype(np.float16), explained=pca.explained_variance_ratio_,
                        train_titles=np.array(len(training_ids)), cutoff=np.array(str(end.date())))
    print("PCA training titles", len(training_ids), "cutoff", str(end.date()),
          "variance at 16, 32, 64, 96", np.cumsum(pca.explained_variance_ratio_)[[15, 31, 63, 95]], flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()

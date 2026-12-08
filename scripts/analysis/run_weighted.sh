#!/usr/bin/env bash
# Time-weighted linear probe (train/val only) on the r06 bank, one run per half-life; output in outputs/analysis/.
# The bge-m3 embedding comes from scripts/encode_news.py (r03).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
A=outputs/analysis; mkdir -p $A
for H in inf 0 0.5 1 2; do
  nice -n 19 $PY scripts/analysis/probe_weighted.py \
    --config configs/experiments/r06_next_open/r06.yaml --halflife $H \
    --emb finbert_cls=data/processed/news_emb_yiyanghkust__finbert-tone-chinese_cls_64.npy \
    --emb bge_m3_cls=data/processed/news_emb_BAAI__bge-m3_cls_64.npy \
    --out $A/probe_w_$H.md > $A/probe_w_$H.log 2>&1
done
